/* ============================================================================
 * GPU-Resident Ideal MFM-MHD Super-Stepping Operator
 * (`src/ml/ml_mhd_substep.cc`)
 *
 * Compiled as GPU_OBJ (CUDA / HIP / OpenMP). Strictly respects:
 *   1. Engine 2 member-only write-fence (zero writes to non-member cells);
 *   2. Single-owner face accounting (interior core-core faces owned here;
 *      core-exterior cross-cut faces owned exclusively by native hydro +
 *      cross-cut magnetic flux ledger with exact boundary magnetic energy
 *      accounting and mid-window prefix recovery);
 *   3. Runtime Dedner parameters (All.DivBcleanParabolicSigma,
 *      All.DivBcleanHyperbolicSigma), piecewise-linear TVD reconstruction from
 *      CellP gradients, and Powell divergence source terms in the HLLD solver;
 *   4. O(N_core) scaling with zero full-domain N_gas scans and deterministic
 *      rank-0 solve + broadcast for bit-consistent multi-GPU parity.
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
#include "ml_engine.h"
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
constexpr int    ML_MHD_HLLD_MAX_SUBSTEPS = 256;
constexpr double ML_MHD_HLLD_CFL          = 0.30;
constexpr double ML_MHD_HLLD_MAX_RELDISP  = 0.40;
constexpr double ML_MHD_DIVB_RATIO_MAX    = 0.50;
constexpr double ML_MHD_SHEAR_AMP_MAX     = 0.25;

struct MhdStats {
    uint64_t calls         = 0ULL;
    uint64_t hlld_calls    = 0ULL;
    uint64_t nn_calls      = 0ULL;
    uint64_t induct_calls  = 0ULL;
    uint64_t substeps_tot  = 0ULL;
    uint64_t vetoes        = 0ULL;
    double   max_divb_seen = 0.0;
    double   eval_ms       = 0.0;
};

static MhdStats g_mhd_stats{};

constexpr int    ML_MHD_NN_IN      = 8;
constexpr int    ML_MHD_NN_H       = 24;
constexpr int    ML_MHD_NN_OUT     = 7;
constexpr int    ML_MHD_AUX_COUNT  = 32;
constexpr int    ML_MHD_MAX_TEACH  = 1024;
constexpr double ML_MHD_VAL_TOL    = 0.30;
constexpr double ML_MHD_XVAL_TOL   = 0.35;
constexpr double ML_MHD_EMAG_DRIFT = 0.35;

struct MlMhdNormBox {
    double   mid[ML_MHD_NN_IN];
    double   half[ML_MHD_NN_IN];
    double   y_scale[ML_MHD_NN_OUT];
    double   train_emag_tot;
    uint64_t holdout_token;
};

static inline void ml_mhd_pack_norm_aux(const MlMhdNormBox &nb, double aux[ML_MHD_AUX_COUNT])
{
    for(int k = 0; k < ML_MHD_AUX_COUNT; k++) { aux[k] = 0.0; }
    for(int f = 0; f < ML_MHD_NN_IN; f++) {
        aux[f]                = nb.mid[f];
        aux[ML_MHD_NN_IN + f] = nb.half[f];
    }
    for(int o = 0; o < ML_MHD_NN_OUT; o++) { aux[16 + o] = nb.y_scale[o]; }
    aux[23] = nb.train_emag_tot;
    aux[24] = (double)nb.holdout_token;
    aux[25] = 3.0; /* magic v3 marker */
}

static inline bool ml_mhd_unpack_norm_aux(const double *aux, uint32_t n_aux, MlMhdNormBox &nb)
{
    if(!aux || n_aux < 26u) { return false; }
    if(!(aux[25] > 2.5 && aux[25] < 3.5)) { return false; }
    for(int f = 0; f < ML_MHD_NN_IN; f++) {
        nb.mid[f]  = aux[f];
        nb.half[f] = aux[ML_MHD_NN_IN + f];
        if(!std::isfinite(nb.mid[f]) || !std::isfinite(nb.half[f]) || !(nb.half[f] > 0.0)) { return false; }
    }
    for(int o = 0; o < ML_MHD_NN_OUT; o++) {
        nb.y_scale[o] = aux[16 + o];
        if(!std::isfinite(nb.y_scale[o]) || !(nb.y_scale[o] > 0.0)) { return false; }
    }
    nb.train_emag_tot = aux[23];
    const double htd  = aux[24];
    if(!std::isfinite(nb.train_emag_tot) || !std::isfinite(htd) || htd < 0.0) { return false; }
    nb.holdout_token = (uint64_t)(htd + 0.5);
    return true;
}

struct MlMhdHoldoutSlot {
    uint64_t            token = 0ULL;
    int                 cnt   = 0;
    std::vector<double> recs;
};

struct MlOpMhdCtx {
    static constexpr int HOLDOUT_RING_SZ = 8;
    int              op_id            = -1;
    int              published        = 0;
    int              validated_xwin   = 0;
    uint64_t         verified_gen     = 0ULL;
    uint64_t         rejected_gen     = 0ULL;
    uint64_t         next_holdout_tok = 1ULL;
    uint64_t         next_pub_tok     = 1ULL;
    double           last_val_rmse    = 1.0;
    double           stat_train_ms    = 0.0;
    MlMhdNormBox     norm{};
    MlMhdHoldoutSlot holdout_ring[HOLDOUT_RING_SZ];
    MlModelLease     win_lease{};

    void release_lease(void)
    {
        if(win_lease.active) {
            MhdExecSpace fg_exec{};
            (void)ml_engine_release_lease_raw(win_lease, &fg_exec);
            win_lease = MlModelLease{};
        }
    }
};

static MlOpMhdCtx g_ml_mhd_ctx{};

KOKKOS_INLINE_FUNCTION
void ml_mhd_mlp_eval_dev(const double *par, const double xin[ML_MHD_NN_IN], double yout[ML_MHD_NN_OUT])
{
    double h0[ML_MHD_NN_H];
    const double *w0 = par;
    const double *b0 = w0 + ML_MHD_NN_H * ML_MHD_NN_IN;
    for(int o = 0; o < ML_MHD_NN_H; o++) {
        double s = b0[o];
        const double *row = w0 + o * ML_MHD_NN_IN;
        for(int k = 0; k < ML_MHD_NN_IN; k++) { s += row[k] * xin[k]; }
        h0[o] = tanh(s);
    }
    double h1[ML_MHD_NN_H];
    const double *w1 = b0 + ML_MHD_NN_H;
    const double *b1 = w1 + ML_MHD_NN_H * ML_MHD_NN_H;
    for(int o = 0; o < ML_MHD_NN_H; o++) {
        double s = b1[o];
        const double *row = w1 + o * ML_MHD_NN_H;
        for(int k = 0; k < ML_MHD_NN_H; k++) { s += row[k] * h0[k]; }
        h1[o] = tanh(s);
    }
    const double *w2 = b1 + ML_MHD_NN_H;
    const double *b2 = w2 + ML_MHD_NN_OUT * ML_MHD_NN_H;
    for(int o = 0; o < ML_MHD_NN_OUT; o++) {
        double s = b2[o];
        const double *row = w2 + o * ML_MHD_NN_H;
        for(int k = 0; k < ML_MHD_NN_H; k++) { s += row[k] * h1[k]; }
        yout[o] = s;
    }
}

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

/* Minmod-style TVD slope limiter keeping reconstructed face value strictly bounded
 * between the two cell-centered states (preserves positivity & monotonicity). */
KOKKOS_INLINE_FUNCTION
double tvd_reconstruct(double val_self, double val_nbr, double grad_dot_dx)
{
    const double diff = val_nbr - val_self;
    if(grad_dot_dx * diff <= 0.0) { return val_self; }
    const double lim = (fabs(grad_dot_dx) < 0.5 * fabs(diff)) ? grad_dot_dx : (0.5 * diff);
    return val_self + lim;
}

struct MhdCellState {
    double mass  = 1.0;
    double vol   = 1.0;
    double h     = 1.0;
    double u     = 1.0;
    Vec3d  pos{};
    Vec3d  vel{};
    Vec3d  VB{};       /* conserved volume-integrated magnetic flux V * B */
    double VPhi  = 0.0;/* volumetric Dedner scalar V * phi = CellP.Phi / Density */
    double divB  = 0.0;
    /* Cell-centered gradients from GIZMO for 2nd-order face reconstruction */
    Vec3d  grad_rho{};
    Vec3d  grad_P{};
    Vec3d  grad_vx{};
    Vec3d  grad_vy{};
    Vec3d  grad_vz{};
    Vec3d  grad_Bx{};
    Vec3d  grad_By{};
    Vec3d  grad_Bz{};
    Vec3d  grad_phi{};
};

struct MhdFaceEdge {
    int    i      = 0; /* core cell i */
    int    j      = 0; /* core cell j (i < j < n_core) */
    Vec3d  A_vec{};    /* oriented MFM face area vector pointing i -> j */
    double A_norm = 0.0;
    Vec3d  dx_ij{};    /* displacement vector pos_j - pos_i (wrapped) */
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
    double   mass;
    double   density;
    double   h;
    double   psize;
    double   u;
    double   cnum;
    double   pos[3];
    double   vel[3];
    double   VB[3];
    double   phi_mass;
    double   divB;
    double   nv_t[6];
    double   grad_rho[3];
    double   grad_P[3];
    double   grad_v[9];
    double   grad_B[9];
    double   grad_phi[3];
#if defined(KERNEL_CRK_FACES)
    double   crk[16];
#endif
};

struct MhdCoreOutWire {
    double VB[3];
    double phi_mass;
    double divB;
    double dv_mhd[3];
    double du_mhd;
    double vol_new;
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
                               int enable_dedner, int use_B, MhdFaceFluxDev &out)
{
    if(!(e.A_norm > 0.0) || !(cL.vol > 0.0) || !(cR.vol > 0.0)) {
        out = {};
        return true;
    }
    const Vec3d n = v_mul(e.A_vec, 1.0 / e.A_norm);
    Vec3d m{}, p{};
    build_basis_dev(n, m, p);

    const double rhoL_c = cL.mass / cL.vol;
    const double rhoR_c = cR.mass / cR.vol;
    const double pL_c   = (gamma - 1.0) * rhoL_c * cL.u;
    const double pR_c   = (gamma - 1.0) * rhoR_c * cR.u;
    if(!(rhoL_c > 0.0) || !(rhoR_c > 0.0) || !(pL_c > 0.0) || !(pR_c > 0.0)) { return false; }

    /* Piecewise-linear TVD-limited face reconstruction at the midpoint x_f = 0.5*(x_i + x_j) */
    const Vec3d half_dx = v_mul(e.dx_ij, 0.5);
    const Vec3d neg_hdx = v_mul(e.dx_ij, -0.5);
    const double rhoL = mhd_fmax(1.0e-30, tvd_reconstruct(rhoL_c, rhoR_c, v_dot(cL.grad_rho, half_dx)));
    const double rhoR = mhd_fmax(1.0e-30, tvd_reconstruct(rhoR_c, rhoL_c, v_dot(cR.grad_rho, neg_hdx)));
    const double pL   = mhd_fmax(1.0e-30, tvd_reconstruct(pL_c,   pR_c,   v_dot(cL.grad_P,   half_dx)));
    const double pR   = mhd_fmax(1.0e-30, tvd_reconstruct(pR_c,   pL_c,   v_dot(cR.grad_P,   neg_hdx)));

    const Vec3d vL_rec = {
        tvd_reconstruct(cL.vel.x, cR.vel.x, v_dot(cL.grad_vx, half_dx)),
        tvd_reconstruct(cL.vel.y, cR.vel.y, v_dot(cL.grad_vy, half_dx)),
        tvd_reconstruct(cL.vel.z, cR.vel.z, v_dot(cL.grad_vz, half_dx))
    };
    const Vec3d vR_rec = {
        tvd_reconstruct(cR.vel.x, cL.vel.x, v_dot(cR.grad_vx, neg_hdx)),
        tvd_reconstruct(cR.vel.y, cL.vel.y, v_dot(cR.grad_vy, neg_hdx)),
        tvd_reconstruct(cR.vel.z, cL.vel.z, v_dot(cR.grad_vz, neg_hdx))
    };

    const Vec3d v_frame = v_mul(v_add(cL.vel, cR.vel), 0.5);
    const Vec3d vL_rel  = v_sub(vL_rec, v_frame);
    const Vec3d vR_rel  = v_sub(vR_rec, v_frame);

    Vec3d BL_lab{}, BR_lab{};
    double phiL = 0.0, phiR = 0.0;
    if(use_B) {
        const Vec3d BL_c = v_mul(cL.VB, 1.0 / cL.vol);
        const Vec3d BR_c = v_mul(cR.VB, 1.0 / cR.vol);
        BL_lab = {
            tvd_reconstruct(BL_c.x, BR_c.x, v_dot(cL.grad_Bx, half_dx)),
            tvd_reconstruct(BL_c.y, BR_c.y, v_dot(cL.grad_By, half_dx)),
            tvd_reconstruct(BL_c.z, BR_c.z, v_dot(cL.grad_Bz, half_dx))
        };
        BR_lab = {
            tvd_reconstruct(BR_c.x, BL_c.x, v_dot(cR.grad_Bx, neg_hdx)),
            tvd_reconstruct(BR_c.y, BL_c.y, v_dot(cR.grad_By, neg_hdx)),
            tvd_reconstruct(BR_c.z, BL_c.z, v_dot(cR.grad_Bz, neg_hdx))
        };
        const double phiL_c = cL.VPhi / cL.vol;
        const double phiR_c = cR.VPhi / cR.vol;
        phiL = tvd_reconstruct(phiL_c, phiR_c, v_dot(cL.grad_phi, half_dx));
        phiR = tvd_reconstruct(phiR_c, phiL_c, v_dot(cR.grad_phi, neg_hdx));
    }

    const double vxL = v_dot(vL_rel, n), vyL = v_dot(vL_rel, m), vzL = v_dot(vL_rel, p);
    const double vxR = v_dot(vR_rel, n), vyR = v_dot(vR_rel, m), vzR = v_dot(vR_rel, p);
    const double BxL = v_dot(BL_lab, n), ByL = v_dot(BL_lab, m), BzL = v_dot(BL_lab, p);
    const double BxR = v_dot(BR_lab, n), ByR = v_dot(BR_lab, m), BzR = v_dot(BR_lab, p);

    double Bx     = 0.5 * (BxL + BxR);
    double phi_st = 0.5 * (phiL + phiR);
    double F_phi  = 0.0;
    if(use_B && enable_dedner && c_h > 0.0) {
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
    const double FB_x   = (use_B && enable_dedner) ? phi_st : 0.0;
    const double FB_y   = use_B ? (-vy_c * Bx) : 0.0;
    const double FB_z   = use_B ? (-vz_c * Bx) : 0.0;

    const Vec3d v_contact = v_add(v_frame, v_mul(n, SM_c));
    const Vec3d F_mom_lab = v_add(v_add(v_mul(n, Fmom_x), v_mul(m, Fmom_y)), v_mul(p, Fmom_z));
    const Vec3d F_B_c     = v_add(v_add(v_mul(n, FB_x),   v_mul(m, FB_y)),   v_mul(p, FB_z));
    const double F_E_lab  = FE_c + v_dot(v_contact, F_mom_lab);
    const Vec3d  F_B_lab  = use_B ? v_sub(F_B_c, v_mul(v_contact, Bx)) : Vec3d{};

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
    [[maybe_unused]] KOKKOS_INLINE_FUNCTION value_type &reference() const { return *val; }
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
    [[maybe_unused]] KOKKOS_INLINE_FUNCTION value_type &reference() const { return *val; }
    KOKKOS_INLINE_FUNCTION result_view_type view() const { return result_view_type(val); }
};

/* Build undirected interior core-core MFM faces (i < j < n_core) via 3D spatial hash
 * and GIZMO's compute_finitevol_faces() + NV_T geometry. Strictly O(N_core). */
static void mhd_build_core_edges(const std::vector<MhdGasWire> &core_w,
                                 std::vector<MhdFaceEdge> &edges_out,
                                 double a_edge = 1.0)
{
    edges_out.clear();
    const int n_core = (int)core_w.size();
    if(n_core <= 1) { return; }

    const double x0 = core_w[0].pos[0], y0 = core_w[0].pos[1], z0 = core_w[0].pos[2];
    double mn[3] = {0.0, 0.0, 0.0}, mx[3] = {0.0, 0.0, 0.0};
    double h_max = 0.0;
    std::vector<double> rx((size_t)n_core), ry((size_t)n_core), rz((size_t)n_core), rh((size_t)n_core);
    for(int i = 0; i < n_core; i++) {
        double dx = core_w[(size_t)i].pos[0] - x0;
        double dy = core_w[(size_t)i].pos[1] - y0;
        double dz = core_w[(size_t)i].pos[2] - z0;
        mhd_wrap_delta(dx, dy, dz);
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
        const MhdGasWire &wi = core_w[(size_t)i];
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
                        if(j <= i) { continue; }
                        double dx = wi.pos[0] - core_w[(size_t)j].pos[0];
                        double dy = wi.pos[1] - core_w[(size_t)j].pos[1];
                        double dz = wi.pos[2] - core_w[(size_t)j].pos[2];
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

                        const MhdGasWire &wj = core_w[(size_t)j];
                        const double Vj = wj.mass / std::max(1.0e-30, wj.density);
                        MhdPairLocal loc_j{};
                        fill_local(wj, loc_j);
                        Vec3<double> Face_Area_Vec = {};
                        double Face_Area_Norm = 0.0, vc1 = 1.0, vc2 = 1.0;
                        compute_finitevol_faces(loc_i, loc_j, kern, rinv, r2, Vi, Vj,
                                                wi.psize, wj.psize, cnumcrit2,
                                                Face_Area_Vec, Face_Area_Norm, vc1, vc2);
                        if(!(Face_Area_Norm > 0.0) || !std::isfinite(Face_Area_Norm)) { continue; }
                        MhdFaceEdge e{};
                        e.i      = i;
                        e.j      = j;
                        e.A_vec  = {-Face_Area_Vec[0], -Face_Area_Vec[1], -Face_Area_Vec[2]};
                        e.A_norm = Face_Area_Norm;
                        e.dx_ij  = {-dx * a_edge, -dy * a_edge, -dz * a_edge}; /* physical pos_j - pos_i */
                        edges_out.push_back(e);
                    }
                }
            }
        }
    }
}

/* Compact GPU MFM-MHD HLLD + Dedner + Powell interior core sub-stepper.
 * Evolves full MHD and hydro-only twin in tandem to extract exact Lorentz
 * momentum/thermal increments (dv_mhd, du_mhd) without double-counting the
 * hydro pressure/gravity advance already produced by the super-step propagator. */
static bool run_hlld_gpu_interior(const std::vector<MhdCellState> &cells_init,
                                  const std::vector<MhdFaceEdge> &edges,
                                  double dt_w,
                                  double gamma,
                                  double u_floor,
                                  int enable_dedner,
                                  double dedner_parabolic_sigma,
                                  double dedner_hyperbolic_sigma,
                                  int &n_substeps_out,
                                  double &max_divb_out,
                                  std::vector<MhdCoreOutWire> &out_wires)
{
    n_substeps_out = 0;
    max_divb_out   = 0.0;
    const int n_core  = (int)cells_init.size();
    const int n_edges = (int)edges.size();
    if(n_core <= 0 || !(dt_w > 0.0)) { return false; }

    const MhdExecSpace exec{};
    Kokkos::View<MhdCellState *, MhdExecSpace> d_cells("ml_mhd_cells", (size_t)n_core);
    Kokkos::View<MhdCellState *, MhdExecSpace> d_hyd("ml_mhd_hyd_ref", (size_t)n_core);
    Kokkos::View<MhdFaceEdge *,  MhdExecSpace> d_edges("ml_mhd_edges", (size_t)std::max(1, n_edges));
    Kokkos::View<double *,       MhdExecSpace> d_acc("ml_mhd_acc", (size_t)n_core * 10u);
    Kokkos::View<double *,       MhdExecSpace> d_hacc("ml_mhd_hacc", (size_t)n_core * 5u);

    {
        auto h_cells = Kokkos::create_mirror_view(d_cells);
        for(int i = 0; i < n_core; i++) { h_cells(i) = cells_init[(size_t)i]; }
        Kokkos::deep_copy(exec, d_cells, h_cells);
        Kokkos::deep_copy(exec, d_hyd,   d_cells);
        if(n_edges > 0) {
            auto h_edges = Kokkos::create_mirror_view(d_edges);
            for(int e = 0; e < n_edges; e++) { h_edges(e) = edges[(size_t)e]; }
            Kokkos::deep_copy(exec, d_edges, h_edges);
            exec.fence(); /* keep h_edges alive until edge H2D copy completes */
        }
        exec.fence(); /* keep h_cells alive until cell H2D copy completes */
    }

    const double cfl            = ML_MHD_HLLD_CFL;
    const double divb_ratio_max = ML_MHD_DIVB_RATIO_MAX;
    const double hyp_sig        = (dedner_hyperbolic_sigma > 0.0) ? dedner_hyperbolic_sigma : 1.0;
    const double par_sig        = (dedner_parabolic_sigma  > 0.0) ? dedner_parabolic_sigma  : 0.2;

    double t_cur = 0.0;
    while(t_cur < dt_w - 1.0e-14 * dt_w) {
        if(n_substeps_out >= ML_MHD_HLLD_MAX_SUBSTEPS) { return false; }

        MhdCflVal cfl_v{};
        Kokkos::parallel_reduce("ml_mhd_cfl", Kokkos::RangePolicy<MhdExecSpace>(exec, 0, n_core),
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
                if(c.h < acc.h_min_core) { acc.h_min_core = c.h; }
                const double dt_i = cfl * c.h / mhd_fmax(1.0e-30, vsig);
                if(dt_i < acc.dt_min) { acc.dt_min = dt_i; }
            }, MhdCflReducer(cfl_v));
        exec.fence("ml_mhd_cfl_fence");
        if(cfl_v.bad) { return false; }

        const double c_h = hyp_sig * cfl_v.c_h;
        double dt_step = cfl_v.dt_min;
        if(enable_dedner && c_h > 0.0) {
            dt_step = std::min(dt_step, cfl * cfl_v.h_min_core / c_h);
        }
        const double dt = std::min(dt_step, dt_w - t_cur);
        if(!(dt > 0.0) || !std::isfinite(dt)) { return false; }

        Kokkos::deep_copy(exec, d_acc,  0.0);
        Kokkos::deep_copy(exec, d_hacc, 0.0);

        int riemann_bad = 0;
        if(n_edges > 0) {
            Kokkos::parallel_reduce("ml_mhd_faces", Kokkos::RangePolicy<MhdExecSpace>(exec, 0, n_edges),
                KOKKOS_LAMBDA(const int eidx, int &bad_acc) {
                    const MhdFaceEdge e = d_edges(eidx);
                    MhdFaceFluxDev fl{}, fl_h{};
                    if(!hlld_dedner_face_flux_dev(d_cells(e.i), d_cells(e.j), e, gamma, c_h, enable_dedner, 1, fl) ||
                       !hlld_dedner_face_flux_dev(d_hyd(e.i),   d_hyd(e.j),   e, gamma, 0.0, 0,             0, fl_h)) {
                        bad_acc += 1;
                        return;
                    }
                    const int oi = 10 * e.i, oj = 10 * e.j;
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

                    const int hi_o = 5 * e.i, hj_o = 5 * e.j;
                    Kokkos::atomic_add(&d_hacc(hi_o + 0), -fl_h.mom.x * dt);
                    Kokkos::atomic_add(&d_hacc(hi_o + 1), -fl_h.mom.y * dt);
                    Kokkos::atomic_add(&d_hacc(hi_o + 2), -fl_h.mom.z * dt);
                    Kokkos::atomic_add(&d_hacc(hi_o + 3), -fl_h.egy   * dt);
                    Kokkos::atomic_add(&d_hacc(hi_o + 4),  fl_h.dvol  * dt);

                    Kokkos::atomic_add(&d_hacc(hj_o + 0),  fl_h.mom.x * dt);
                    Kokkos::atomic_add(&d_hacc(hj_o + 1),  fl_h.mom.y * dt);
                    Kokkos::atomic_add(&d_hacc(hj_o + 2),  fl_h.mom.z * dt);
                    Kokkos::atomic_add(&d_hacc(hj_o + 3),  fl_h.egy   * dt);
                    Kokkos::atomic_add(&d_hacc(hj_o + 4), -fl_h.dvol  * dt);
                }, Kokkos::Sum<int>(riemann_bad));
            exec.fence("ml_mhd_faces_fence");
            if(riemann_bad > 0) { return false; }
        }

        MhdStepDiagVal diag{};
        Kokkos::parallel_reduce("ml_mhd_update", Kokkos::RangePolicy<MhdExecSpace>(exec, 0, n_core),
            KOKKOS_LAMBDA(const int i, MhdStepDiagVal &da) {
                MhdCellState c = d_cells(i);
                const int oi = 10 * i;
                const double divB_i = d_acc(oi + 8);
                const Vec3d Bi_old  = v_mul(c.VB, 1.0 / c.vol);

                /* Powell 8-wave divergence source terms matching hydro_force_loop.cc:945-948 */
                const Vec3d pow_dP  = v_mul(Bi_old, -divB_i * dt);
                const Vec3d pow_dVB = v_mul(c.vel,  -divB_i * dt);
                const double pow_dE = -divB_i * v_dot(c.vel, Bi_old) * dt;

                const double E_tot_old = c.mass * (c.u + 0.5 * v_n2(c.vel)) + 0.5 * v_n2(c.VB) / c.vol;
                Vec3d P_new     = v_add(v_add(v_mul(c.vel, c.mass), {d_acc(oi + 0), d_acc(oi + 1), d_acc(oi + 2)}), pow_dP);
                double E_new    = E_tot_old + d_acc(oi + 3) + pow_dE;
                Vec3d VB_new    = v_add(v_add(c.VB, {d_acc(oi + 4), d_acc(oi + 5), d_acc(oi + 6)}), pow_dVB);
                double VPhi_new = c.VPhi + d_acc(oi + 7);
                const double vol_new = c.vol + d_acc(oi + 9);
                if(!(vol_new > 0.1 * c.vol) || !isfinite(vol_new)) {
                    da.fail_code = 1;
                    return;
                }
                if(enable_dedner && c_h > 0.0) {
                    const double damp_rate = par_sig * c_h / mhd_fmax(1.0e-30, c.h);
                    VPhi_new *= exp(-mhd_fmin(50.0, dt * damp_rate));
                }

                const Vec3d v_new = v_mul(P_new, 1.0 / c.mass);
                const double E_kin_new = 0.5 * c.mass * v_n2(v_new);
                const double E_mag_new = 0.5 * v_n2(VB_new) / vol_new;
                const double u_new     = (E_new - E_kin_new - E_mag_new) / c.mass;
                if(!(u_new >= u_floor) || !isfinite(u_new)) {
                    da.fail_code = 1;
                    return;
                }

                /* Advance hydro-only twin for exact Lorentz delta extraction (fail-closed) */
                MhdCellState ch = d_hyd(i);
                const int ho = 5 * i;
                const double Eh_old = ch.mass * (ch.u + 0.5 * v_n2(ch.vel));
                const Vec3d Ph_new  = v_add(v_mul(ch.vel, ch.mass), {d_hacc(ho + 0), d_hacc(ho + 1), d_hacc(ho + 2)});
                const double volh   = ch.vol + d_hacc(ho + 4);
                if(!(volh > 0.1 * ch.vol) || !isfinite(volh)) {
                    da.fail_code = 1;
                    return;
                }
                const Vec3d vh_new = v_mul(Ph_new, 1.0 / ch.mass);
                const double uh_new = (Eh_old + d_hacc(ho + 3) - 0.5 * ch.mass * v_n2(vh_new)) / ch.mass;
                if(!(uh_new >= u_floor) || !isfinite(uh_new)) {
                    da.fail_code = 1;
                    return;
                }
                ch.vel = vh_new;
                ch.u   = uh_new;
                ch.vol = volh;
                d_hyd(i) = ch;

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
    auto h_hyd   = Kokkos::create_mirror_view(d_hyd);
    Kokkos::deep_copy(exec, h_cells, d_cells);
    Kokkos::deep_copy(exec, h_hyd,   d_hyd);
    exec.fence("ml_mhd_d2h_fence");

    out_wires.resize((size_t)n_core);
    for(int i = 0; i < n_core; i++) {
        const MhdCellState &c  = h_cells(i);
        const MhdCellState &ch = h_hyd(i);
        MhdCoreOutWire &ow = out_wires[(size_t)i];
        ow.VB[0]     = c.VB.x;
        ow.VB[1]     = c.VB.y;
        ow.VB[2]     = c.VB.z;
        ow.phi_mass  = c.VPhi * (c.mass / c.vol);
        ow.divB      = c.divB;
        ow.dv_mhd[0] = c.vel.x - ch.vel.x;
        ow.dv_mhd[1] = c.vel.y - ch.vel.y;
        ow.dv_mhd[2] = c.vel.z - ch.vel.z;
        ow.du_mhd    = c.u - ch.u;
        ow.vol_new   = c.vol;
    }
    return true;
}

/* Strictly SO(3)-equivariant intrinsic local orthonormal triad (e0, e1, e2) + 8 SO(3)-invariant
 * dimensionless physics features per gas cell. */
KOKKOS_INLINE_FUNCTION
void ml_mhd_build_triad_and_features_dev(const MhdCellState &cs, double dt_w, double gamma_val,
                                         double u_floor, Vec3d &e0, Vec3d &e1, Vec3d &e2,
                                         double &vb_sc_out, double &cf_out,
                                         double xf[ML_MHD_NN_IN])
{
    const double vol  = mhd_fmax(1.0e-30, cs.vol);
    const double rho  = mhd_fmax(1.0e-30, cs.mass / vol);
    const double u_i  = mhd_fmax(u_floor, cs.u);
    const double pr   = mhd_fmax(1.0e-30, (gamma_val - 1.0) * rho * u_i);
    const double hi   = mhd_fmax(1.0e-30, cs.h);
    const Vec3d  B    = v_mul(cs.VB, 1.0 / vol);
    const double B2   = v_n2(B);
    const double Bmag = sqrt(B2);
    const double cf   = fast_speed_dev(rho, pr, B2, Bmag, gamma_val);
    const Vec3d  J    = {
        cs.grad_Bz.y - cs.grad_By.z,
        cs.grad_Bx.z - cs.grad_Bz.x,
        cs.grad_By.x - cs.grad_Bx.y
    };
    const double Jmag = sqrt(v_n2(J));
    const double gPmag = sqrt(v_n2(cs.grad_P));

    if(Bmag > 1.0e-30)      { e0 = v_mul(B, 1.0 / Bmag); }
    else if(Jmag > 1.0e-30) { e0 = v_mul(J, 1.0 / Jmag); }
    else if(gPmag > 1.0e-30){ e0 = v_mul(cs.grad_P, 1.0 / gPmag); }
    else                    { e0 = {1.0, 0.0, 0.0}; }

    auto ortho_ok = false;
    const Vec3d cands[3] = {J, cs.grad_P, cs.grad_rho};
    for(int c = 0; c < 3; c++) {
        const Vec3d p = v_sub(cands[c], v_mul(e0, v_dot(cands[c], e0)));
        const double pn = sqrt(v_n2(p));
        if(pn > 1.0e-30) {
            e1 = v_mul(p, 1.0 / pn);
            e2 = {e0.y * e1.z - e0.z * e1.y, e0.z * e1.x - e0.x * e1.z, e0.x * e1.y - e0.y * e1.x};
            ortho_ok = true;
            break;
        }
    }
    if(!ortho_ok) { build_basis_dev(e0, e1, e2); }

    const double inv_beta = 0.5 * B2 / pr;
    const double n_wave   = mhd_fmax(1.0e-4, cf * dt_w / hi);
    const double div_v    = cs.grad_vx.x + cs.grad_vy.y + cs.grad_vz.z;
    const Vec3d  e0_gv    = {v_dot(e0, cs.grad_vx), v_dot(e0, cs.grad_vy), v_dot(e0, cs.grad_vz)};
    const double stretch  = v_dot(e0, e0_gv);
    const double inv_Bh   = hi / mhd_fmax(1.0e-30, Bmag);
    const double inv_rcf  = dt_w / mhd_fmax(1.0e-30, rho * cf);

    xf[0] = log(1.0 + inv_beta);
    xf[1] = log(n_wave);
    xf[2] = mhd_fmax(-4.0, mhd_fmin(4.0, div_v * dt_w));
    xf[3] = mhd_fmax(-4.0, mhd_fmin(4.0, stretch * dt_w));
    xf[4] = mhd_fmax(-4.0, mhd_fmin(4.0, v_dot(J, e1) * dt_w * inv_Bh));
    xf[5] = mhd_fmax(-4.0, mhd_fmin(4.0, v_dot(J, e2) * dt_w * inv_Bh));
    xf[6] = mhd_fmax(-4.0, mhd_fmin(4.0, v_dot(cs.grad_P, e0) * inv_rcf));
    xf[7] = mhd_fmax(-4.0, mhd_fmin(4.0, v_dot(cs.grad_P, e1) * inv_rcf));

    vb_sc_out = mhd_fmax(1.0e-30, sqrt(v_n2(cs.VB)));
    cf_out    = mhd_fmax(1.0e-30, cf);
}

/* One-shot O(1) GPU SO(3)-equivariant neural MHD macro-step with exact global magnetic flux
 * conservation (sum dVB == 0), exact global Lorentz momentum conservation (sum m*dv == 0),
 * analytical Dedner parabolic damping, and strict fail-closed OOD/energy guards. */
static bool run_mhd_neural_gpu_interior(const std::vector<MhdCellState> &cells,
                                        const std::vector<MhdFaceEdge> &edges,
                                        double dt_w, double gamma_val, double u_floor,
                                        int enable_dedner, double par_sigma, double hyp_sigma,
                                        const double *dev_params, const MlMhdNormBox &nb,
                                        double &max_divb_out,
                                        std::vector<MhdCoreOutWire> &out_wires)
{
    max_divb_out = 0.0;
    const int n_core = (int)cells.size();
    if(n_core <= 0 || !dev_params) { return false; }

    const MhdExecSpace exec{};
    Kokkos::View<MhdCellState *, MhdExecSpace> d_cells("ml_mhd_nn_cells", (size_t)n_core);
    auto h_cells = Kokkos::create_mirror_view(d_cells);
    for(int i = 0; i < n_core; i++) { h_cells(i) = cells[(size_t)i]; }
    Kokkos::deep_copy(exec, d_cells, h_cells);
    exec.fence();

    Kokkos::View<double *[7], MhdExecSpace> d_pred("ml_mhd_nn_pred", (size_t)n_core); /* dVB[3], dv[3], du */
    Kokkos::View<double *,    MhdExecSpace> d_phi1("ml_mhd_nn_phi1", (size_t)n_core);

    int ood_bad = 0;
    Kokkos::parallel_reduce("ml_mhd_nn_infer",
        Kokkos::RangePolicy<MhdExecSpace>(exec, 0, n_core),
        KOKKOS_LAMBDA(const int i, int &bad_acc) {
            const MhdCellState cs = d_cells(i);
            Vec3d e0, e1, e2;
            double vb_sc = 1.0, cf_i = 1.0;
            double xf[ML_MHD_NN_IN];
            ml_mhd_build_triad_and_features_dev(cs, dt_w, gamma_val, u_floor, e0, e1, e2, vb_sc, cf_i, xf);

            double xn[ML_MHD_NN_IN];
            for(int f = 0; f < ML_MHD_NN_IN; f++) {
                const double z = (xf[f] - nb.mid[f]) / nb.half[f];
                if(!isfinite(z) || fabs(z) > 4.5) { bad_acc += 1; return; }
                xn[f] = (z < -4.0) ? -4.0 : ((z > 4.0) ? 4.0 : z);
            }
            double yo[ML_MHD_NN_OUT] = {0.0};
            ml_mhd_mlp_eval_dev(dev_params, xn, yo);
            for(int o = 0; o < ML_MHD_NN_OUT; o++) {
                yo[o] *= nb.y_scale[o];
                if(!isfinite(yo[o]) || fabs(yo[o]) > 4.0) { bad_acc += 1; return; }
            }
            const double dvb0 = yo[0] * vb_sc, dvb1 = yo[1] * vb_sc, dvb2 = yo[2] * vb_sc;
            const double dv0  = yo[3] * cf_i,  dv1  = yo[4] * cf_i,  dv2  = yo[5] * cf_i;
            const double du_i = yo[6] * mhd_fmax(u_floor, cs.u);
            if(cs.u + du_i < 0.5 * u_floor) { bad_acc += 1; return; }

            d_pred(i, 0) = dvb0 * e0.x + dvb1 * e1.x + dvb2 * e2.x;
            d_pred(i, 1) = dvb0 * e0.y + dvb1 * e1.y + dvb2 * e2.y;
            d_pred(i, 2) = dvb0 * e0.z + dvb1 * e1.z + dvb2 * e2.z;
            d_pred(i, 3) = dv0  * e0.x + dv1  * e1.x + dv2  * e2.x;
            d_pred(i, 4) = dv0  * e0.y + dv1  * e1.y + dv2  * e2.y;
            d_pred(i, 5) = dv0  * e0.z + dv1  * e1.z + dv2  * e2.z;
            d_pred(i, 6) = du_i;

            double phi_m1 = cs.VPhi * (cs.mass / mhd_fmax(1.0e-30, cs.vol));
            if(enable_dedner) {
                const double c_h_i = hyp_sigma * cf_i;
                const double damp  = exp(-mhd_fmin(50.0, par_sigma * c_h_i * dt_w / mhd_fmax(1.0e-30, cs.h)));
                phi_m1 *= damp;
            }
            d_phi1(i) = isfinite(phi_m1) ? phi_m1 : 0.0;
        }, Kokkos::Sum<int>(ood_bad));
    exec.fence("ml_mhd_nn_infer_fence");
    if(ood_bad > 0) { return false; }

    auto h_pred = Kokkos::create_mirror_view(d_pred);
    auto h_phi1 = Kokkos::create_mirror_view(d_phi1);
    Kokkos::deep_copy(exec, h_pred, d_pred);
    Kokkos::deep_copy(exec, h_phi1, d_phi1);
    exec.fence("ml_mhd_nn_d2h_fence");

    /* Exact global discrete magnetic flux (sum dVB == 0) & Lorentz momentum (sum m*dv == 0) projection */
    double dvb_sum[3] = {0.0, 0.0, 0.0}, dp_sum[3] = {0.0, 0.0, 0.0};
    double v_tot = 0.0, m_tot = 0.0, emag0 = 0.0;
    for(int i = 0; i < n_core; i++) {
        const MhdCellState &cs = cells[(size_t)i];
        v_tot += cs.vol;
        m_tot += cs.mass;
        emag0 += 0.5 * v_n2(cs.VB) / std::max(1.0e-30, cs.vol);
        for(int d = 0; d < 3; d++) {
            dvb_sum[d] += h_pred(i, d);
            dp_sum[d]  += cs.mass * h_pred(i, 3 + d);
        }
    }
    if(!(v_tot > 0.0) || !(m_tot > 0.0)) { return false; }

    out_wires.resize((size_t)n_core);
    double emag1 = 0.0;
    for(int i = 0; i < n_core; i++) {
        const MhdCellState &cs = cells[(size_t)i];
        MhdCoreOutWire &ow = out_wires[(size_t)i];
        const double wv = cs.vol / v_tot;
        ow.VB[0]     = cs.VB.x + h_pred(i, 0) - wv * dvb_sum[0];
        ow.VB[1]     = cs.VB.y + h_pred(i, 1) - wv * dvb_sum[1];
        ow.VB[2]     = cs.VB.z + h_pred(i, 2) - wv * dvb_sum[2];
        ow.dv_mhd[0] = h_pred(i, 3) - dp_sum[0] / m_tot;
        ow.dv_mhd[1] = h_pred(i, 4) - dp_sum[1] / m_tot;
        ow.dv_mhd[2] = h_pred(i, 5) - dp_sum[2] / m_tot;
        ow.du_mhd    = std::max(u_floor - cs.u, h_pred(i, 6));
        ow.phi_mass  = h_phi1(i);
        ow.divB      = 0.0;
        ow.vol_new   = cs.vol;
        const double b1_2 = ow.VB[0]*ow.VB[0] + ow.VB[1]*ow.VB[1] + ow.VB[2]*ow.VB[2];
        if(!std::isfinite(b1_2) || !std::isfinite(ow.du_mhd) || !std::isfinite(ow.phi_mass)) { return false; }
        emag1 += 0.5 * b1_2 / std::max(1.0e-30, cs.vol);
    }
    /* Recompute divB directly from the proposed magnetic field across the core edge stencil
     * and enforce the same divB/B stability bound as HLLD (fail closed to HLLD fallback if violated). */
    std::vector<double> divb_num((size_t)n_core, 0.0);
    for(const MhdFaceEdge &e : edges) {
        const double vi = std::max(1.0e-30, cells[(size_t)e.i].vol);
        const double vj = std::max(1.0e-30, cells[(size_t)e.j].vol);
        const double bfx = 0.5 * (out_wires[(size_t)e.i].VB[0] / vi + out_wires[(size_t)e.j].VB[0] / vj);
        const double bfy = 0.5 * (out_wires[(size_t)e.i].VB[1] / vi + out_wires[(size_t)e.j].VB[1] / vj);
        const double bfz = 0.5 * (out_wires[(size_t)e.i].VB[2] / vi + out_wires[(size_t)e.j].VB[2] / vj);
        const double flux_b = bfx * e.A_vec.x + bfy * e.A_vec.y + bfz * e.A_vec.z;
        divb_num[(size_t)e.i] += flux_b;
        divb_num[(size_t)e.j] -= flux_b;
    }
    double max_dr = 0.0;
    for(int i = 0; i < n_core; i++) {
        const double vi = std::max(1.0e-30, cells[(size_t)i].vol);
        /* Store integrated face sum sum_f (B_f . A_f) matching HLLD & native Dedner CellP[i].divB,
         * and divide by volume only for the dimensionless |divB|*h/|B| stability diagnostic. */
        out_wires[(size_t)i].divB = divb_num[(size_t)i];
        const double divb_vol = divb_num[(size_t)i] / vi;
        const double bmag_i = sqrt(out_wires[(size_t)i].VB[0]*out_wires[(size_t)i].VB[0] +
                                   out_wires[(size_t)i].VB[1]*out_wires[(size_t)i].VB[1] +
                                   out_wires[(size_t)i].VB[2]*out_wires[(size_t)i].VB[2]) / vi;
        if(bmag_i > 1.0e-30 && cells[(size_t)i].h > 0.0) {
            const double dr = std::fabs(divb_vol) * cells[(size_t)i].h / bmag_i;
            if(!std::isfinite(dr)) { return false; }
            if(dr > max_dr) { max_dr = dr; }
        }
    }
    max_divb_out = max_dr;
    if(max_dr > ML_MHD_DIVB_RATIO_MAX) { return false; }
    /* Fail closed if global magnetic energy jumps > 50% on a single macro-step */
    if(emag0 > 1.0e-30 && std::fabs(emag1 - emag0) > 0.50 * emag0) { return false; }
    return true;
}

static bool ml_mhd_verify_new_gen_rmse_collective(MPI_Comm comm, const MlModelLease &lease,
                                                  const MlMhdNormBox &nb)
{
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    int acc_ok = 0;
    double rmse = 1.0;
    if(rank == 0) {
        const auto &sl = g_ml_mhd_ctx.holdout_ring[nb.holdout_token % (uint64_t)MlOpMhdCtx::HOLDOUT_RING_SZ];
        const int rec_w = ML_MHD_NN_IN + ML_MHD_NN_OUT + 1;
        if(sl.token == nb.holdout_token && sl.cnt > 0 &&
           sl.recs.size() >= (size_t)sl.cnt * (size_t)rec_w && lease.active) {
            std::vector<double> cpar(lease.arch.n_params, 0.0);
            if(ml_engine_copy_leased_params_host(lease, cpar.data(), lease.arch.n_params)) {
                double mse = 0.0;
                int nv = 0, fin_ok = 1;
                for(int s = 0; s < sl.cnt; s++) {
                    const double *row = &sl.recs[(size_t)s * (size_t)rec_w];
                    double xn[ML_MHD_NN_IN], yo[ML_MHD_NN_OUT] = {0.0};
                    for(int f = 0; f < ML_MHD_NN_IN; f++) { xn[f] = std::max(-4.0, std::min(4.0, row[f])); }
                    ml_mhd_mlp_eval_dev(cpar.data(), xn, yo);
                    for(int o = 0; o < ML_MHD_NN_OUT; o++) {
                        const double err = (yo[o] - row[ML_MHD_NN_IN + o]) * nb.y_scale[o];
                        if(std::isfinite(err)) { mse += err * err; nv++; }
                        else { fin_ok = 0; break; }
                    }
                    if(!fin_ok) { break; }
                }
                if(fin_ok && nv > 0) {
                    rmse = sqrt(mse / (double)nv);
                    if(std::isfinite(rmse) && rmse < ML_MHD_VAL_TOL) { acc_ok = 1; }
                }
            }
        }
    }
    MPI_Bcast(&acc_ok, 1, MPI_INT, 0, comm);
    MPI_Bcast(&rmse,   1, MPI_DOUBLE, 0, comm);
    g_ml_mhd_ctx.last_val_rmse = rmse;
    return (acc_ok != 0);
}

static void ml_mhd_submit_async_dag_train(MPI_Comm comm, uint64_t topo_epoch,
                                          const std::vector<MhdCellState> &cells,
                                          const std::vector<MhdCoreOutWire> &hlld_out,
                                          double dt_w, double gamma_val, double u_floor,
                                          double emag_tot)
{
    if(g_ml_mhd_ctx.op_id < 0 && !ml_op_mhd_init()) { return; }
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    const auto t0 = std::chrono::steady_clock::now();

    int pushed_ho = 0, pushed_cnt = 0;
    uint64_t pushed_htok = 0ULL;
    std::vector<double> pushed_recs;

    if(rank == 0 && (int)cells.size() >= 32 && cells.size() == hlld_out.size()) {
        MlDagSlotStatus dst{};
        if(!(ml_engine_dag_get_slot_status(g_ml_mhd_ctx.op_id, 0, dst) && dst.chain_running)) {
            const int n_core = (int)cells.size();
            const int stride = std::max(1, (n_core + ML_MHD_MAX_TEACH - 1) / ML_MHD_MAX_TEACH);
            std::vector<double> X_raw, Y_raw;
            X_raw.reserve((size_t)ML_MHD_MAX_TEACH * (size_t)ML_MHD_NN_IN);
            Y_raw.reserve((size_t)ML_MHD_MAX_TEACH * (size_t)ML_MHD_NN_OUT);
            for(int i = 0; i < n_core; i += stride) {
                const MhdCellState &cs = cells[(size_t)i];
                const MhdCoreOutWire &ow = hlld_out[(size_t)i];
                Vec3d e0, e1, e2;
                double vb_sc = 1.0, cf_i = 1.0;
                double xf[ML_MHD_NN_IN];
                ml_mhd_build_triad_and_features_dev(cs, dt_w, gamma_val, u_floor, e0, e1, e2, vb_sc, cf_i, xf);
                const Vec3d dVB = {ow.VB[0] - cs.VB.x, ow.VB[1] - cs.VB.y, ow.VB[2] - cs.VB.z};
                const Vec3d dv  = {ow.dv_mhd[0], ow.dv_mhd[1], ow.dv_mhd[2]};
                double yf[ML_MHD_NN_OUT] = {
                    v_dot(dVB, e0) / vb_sc, v_dot(dVB, e1) / vb_sc, v_dot(dVB, e2) / vb_sc,
                    v_dot(dv,  e0) / cf_i,  v_dot(dv,  e1) / cf_i,  v_dot(dv,  e2) / cf_i,
                    ow.du_mhd / std::max(u_floor, cs.u)
                };
                bool ok_s = true;
                for(int f = 0; f < ML_MHD_NN_IN;  f++) { if(!std::isfinite(xf[f])) { ok_s = false; break; } }
                for(int o = 0; o < ML_MHD_NN_OUT; o++) { if(!std::isfinite(yf[o]) || std::fabs(yf[o]) > 4.0) { ok_s = false; break; } }
                if(!ok_s) { continue; }
                for(int f = 0; f < ML_MHD_NN_IN;  f++) { X_raw.push_back(xf[f]); }
                for(int o = 0; o < ML_MHD_NN_OUT; o++) { Y_raw.push_back(yf[o]); }
            }
            const int n_sam = (int)(Y_raw.size() / (size_t)ML_MHD_NN_OUT);
            if(n_sam >= 32) {
                MlMhdNormBox nb{};
                nb.train_emag_tot = emag_tot;
                for(int f = 0; f < ML_MHD_NN_IN; f++) {
                    double lo = X_raw[(size_t)f], hi = X_raw[(size_t)f];
                    for(int s = 1; s < n_sam; s++) {
                        const double v = X_raw[(size_t)s * (size_t)ML_MHD_NN_IN + (size_t)f];
                        if(v < lo) { lo = v; } if(v > hi) { hi = v; }
                    }
                    nb.mid[f]  = 0.5 * (lo + hi);
                    nb.half[f] = std::max(0.25, 0.5 * (hi - lo));
                }
                for(int o = 0; o < ML_MHD_NN_OUT; o++) {
                    double m = 0.05;
                    for(int s = 0; s < n_sam; s++) {
                        const double a = std::fabs(Y_raw[(size_t)s * (size_t)ML_MHD_NN_OUT + (size_t)o]);
                        if(a > m) { m = a; }
                    }
                    nb.y_scale[o] = std::max(0.05, std::min(4.0, m));
                }
                const int rec_w = ML_MHD_NN_IN + ML_MHD_NN_OUT + 1;
                const uint64_t htok = g_ml_mhd_ctx.next_holdout_tok++;
                nb.holdout_token = htok;
                std::vector<double> tr_recs, ho_recs;
                std::vector<uint64_t> tr_keys;
                int ho_cnt = 0;
                for(int s = 0; s < n_sam; s++) {
                    double row[ML_MHD_NN_IN + ML_MHD_NN_OUT + 1];
                    for(int f = 0; f < ML_MHD_NN_IN; f++) {
                        row[f] = (X_raw[(size_t)s * (size_t)ML_MHD_NN_IN + (size_t)f] - nb.mid[f]) / nb.half[f];
                    }
                    for(int o = 0; o < ML_MHD_NN_OUT; o++) {
                        row[ML_MHD_NN_IN + o] = Y_raw[(size_t)s * (size_t)ML_MHD_NN_OUT + (size_t)o] / nb.y_scale[o];
                    }
                    row[ML_MHD_NN_IN + ML_MHD_NN_OUT] = 1.0;
                    if((s % 7) == 0) {
                        for(int j = 0; j < rec_w; j++) { ho_recs.push_back(row[j]); }
                        ho_cnt++;
                    } else {
                        for(int j = 0; j < rec_w; j++) { tr_recs.push_back(row[j]); }
                        tr_keys.push_back((uint64_t)(s + 1));
                    }
                }
                if(tr_keys.size() >= 24u && ho_cnt > 0 &&
                   ml_engine_set_slot_owner(g_ml_mhd_ctx.op_id, 0, 0) &&
                   ml_engine_stage_samples_host(g_ml_mhd_ctx.op_id, 0, tr_recs.data(), tr_keys.data(),
                                                nullptr, (int)tr_keys.size(), false)) {
                    MlDagRequest dreq{};
                    dreq.topology_epoch = topo_epoch;
                    dreq.split_seed     = g_ml_mhd_ctx.next_pub_tok++;
                    dreq.total_steps    = 64;
                    dreq.quantum_steps  = 4;
                    dreq.priority       = 3.2;
                    dreq.warm_start     = 0;
                    dreq.local_only     = 0;
                    dreq.n_aux          = (uint32_t)ML_MHD_AUX_COUNT;
                    ml_mhd_pack_norm_aux(nb, dreq.aux);
                    dreq.meta.valid          = 1;
                    dreq.meta.phi_scale      = 1.0;
                    dreq.meta.ood_max_norm   = 4.0;
                    dreq.meta.topology_epoch = topo_epoch;
                    for(int f = 0; f < ML_MHD_NN_IN; f++) {
                        dreq.meta.in_min[f] = -4.0;
                        dreq.meta.in_max[f] =  4.0;
                    }
                    if(ml_engine_dag_submit(g_ml_mhd_ctx.op_id, 0, dreq) != 0ULL) {
                        auto &sl = g_ml_mhd_ctx.holdout_ring[htok % (uint64_t)MlOpMhdCtx::HOLDOUT_RING_SZ];
                        sl.token = htok;
                        sl.cnt   = ho_cnt;
                        sl.recs  = ho_recs;
                        pushed_ho   = 1;
                        pushed_htok = htok;
                        pushed_cnt  = ho_cnt;
                        pushed_recs = std::move(ho_recs);
                    }
                }
            }
        }
    }
    uint64_t sync_u64[4] = {
        (uint64_t)(pushed_ho ? 1 : 0),
        g_ml_mhd_ctx.next_holdout_tok,
        pushed_htok,
        (uint64_t)(pushed_cnt > 0 ? pushed_cnt : 0)
    };
    MPI_Bcast(sync_u64, 4, MPI_UINT64_T, 0, comm);
    g_ml_mhd_ctx.next_holdout_tok = sync_u64[1];
    if(sync_u64[0] != 0ULL && sync_u64[3] > 0ULL) {
        const size_t n_dbl = (size_t)sync_u64[3] * (size_t)(ML_MHD_NN_IN + ML_MHD_NN_OUT + 1);
        if(rank != 0) { pushed_recs.resize(n_dbl); }
        MPI_Bcast(pushed_recs.data(), (int)n_dbl, MPI_DOUBLE, 0, comm);
        if(rank != 0) {
            auto &sl = g_ml_mhd_ctx.holdout_ring[sync_u64[2] % (uint64_t)MlOpMhdCtx::HOLDOUT_RING_SZ];
            sl.token = sync_u64[2];
            sl.cnt   = (int)sync_u64[3];
            sl.recs  = std::move(pushed_recs);
        }
    }
    g_ml_mhd_ctx.stat_train_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

} /* anonymous namespace */

bool ml_op_mhd_init(void)
{
    if(g_ml_mhd_ctx.op_id >= 0) { return true; }
    MlOperatorSpec sp{};
    std::snprintf(sp.name, sizeof(sp.name), "ml_op_mhd_macro");
    sp.n_slots              = 1;
    sp.topology_invariant   = 1;
    sp.arch.in_dim          = ML_MHD_NN_IN;
    sp.arch.raw_out_dim     = ML_MHD_NN_OUT;
    sp.arch.val_target_dim  = ML_MHD_NN_OUT;
    sp.arch.grad_target_dim = 0;
    sp.arch.head_kind       = ML_HEAD_VECTOR;
    sp.arch.n_layers        = 3;
    sp.arch.n_aux           = (uint32_t)ML_MHD_AUX_COUNT;
    sp.arch.layers[0]       = {ML_LAYER_DENSE, ML_MHD_NN_IN, ML_MHD_NN_H,   ML_ACT_TANH,   0, 0, 0, 0};
    sp.arch.layers[1]       = {ML_LAYER_DENSE, ML_MHD_NN_H,  ML_MHD_NN_H,   ML_ACT_TANH,   0, 0, 0, 0};
    sp.arch.layers[2]       = {ML_LAYER_DENSE, ML_MHD_NN_H,  ML_MHD_NN_OUT, ML_ACT_LINEAR, 0, 0, 0, 0};
    sp.loss                 = {ML_LOSS_HUBER_ABS, 0.1, 0.25, 1.0, 0.0};
    sp.opt                  = {ML_OPT_ADAM, 0.01, 1.0e-4, 10.0};
    sp.gate                 = {0.20, 0.45, 1.20, 0.1, 0.05};
    g_ml_mhd_ctx.op_id = ml_engine_register_operator(sp, false);
    return (g_ml_mhd_ctx.op_id >= 0);
}

void ml_op_mhd_reset_stats(void)
{
    g_mhd_stats = MhdStats{};
    g_ml_mhd_ctx.release_lease();
    g_ml_mhd_ctx.published      = 0;
    g_ml_mhd_ctx.validated_xwin = 0;
    g_ml_mhd_ctx.verified_gen   = 0ULL;
    g_ml_mhd_ctx.rejected_gen   = 0ULL;
    g_ml_mhd_ctx.last_val_rmse  = 1.0;
    g_ml_mhd_ctx.stat_train_ms  = 0.0;
}

void ml_op_mhd_finalize(void)
{
    g_ml_mhd_ctx.release_lease();
}

void ml_op_mhd_get_stats(uint64_t *calls, uint64_t *hlld_calls, uint64_t *induct_calls,
                         uint64_t *substeps_tot, uint64_t *vetoes,
                         double *max_divb_seen, double *eval_ms,
                         uint64_t *nn_calls, int *published_out,
                         int *xval_out, double *val_rmse_out,
                         double *train_ms_out)
{
    if(calls)         { *calls         = g_mhd_stats.calls; }
    if(hlld_calls)    { *hlld_calls    = g_mhd_stats.hlld_calls; }
    if(induct_calls)  { *induct_calls  = g_mhd_stats.induct_calls; }
    if(substeps_tot)  { *substeps_tot  = g_mhd_stats.substeps_tot; }
    if(vetoes)        { *vetoes        = g_mhd_stats.vetoes; }
    if(max_divb_seen) { *max_divb_seen = g_mhd_stats.max_divb_seen; }
    if(eval_ms)       { *eval_ms       = g_mhd_stats.eval_ms; }
    if(nn_calls)      { *nn_calls      = g_mhd_stats.nn_calls; }
    if(published_out) { *published_out = g_ml_mhd_ctx.published; }
    if(xval_out)      { *xval_out      = g_ml_mhd_ctx.validated_xwin; }
    if(val_rmse_out)  { *val_rmse_out  = g_ml_mhd_ctx.last_val_rmse; }
    if(train_ms_out)  { *train_ms_out  = g_ml_mhd_ctx.stat_train_ms; }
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
                                       MlMhdWindowResult &res_out,
                                       double a0,
                                       double a1,
                                       double H0,
                                       bool use_neural,
                                       uint64_t topo_epoch)
{
    (void)core_vel_end;
    res_out = MlMhdWindowResult{};
    const bool is_comov = (All.ComovingIntegrationOn != 0);
    if(!(dt_w > 0.0) || !std::isfinite(dt_w)) { return false; }
    if(is_comov && (!std::isfinite(a0) || !(a0 > 0.0) || !std::isfinite(a1) || !(a1 > 0.0) ||
                    !std::isfinite(H0) || std::fabs(std::log(a1 / a0)) > 0.01 + 1.0e-12)) {
        g_mhd_stats.vetoes++;
        return false;
    }
    const double a0_e = is_comov ? a0 : 1.0;
    const double a1_e = is_comov ? a1 : 1.0;
    const double H0_e = is_comov ? H0 : 0.0;
    const double a0_2   = a0_e * a0_e;
    const double a0_3   = a0_2 * a0_e;
    const double a0_4   = a0_3 * a0_e;
    const double inv_a0 = 1.0 / a0_e;
    const double inv_a1 = 1.0 / a1_e;

    const auto t0 = std::chrono::steady_clock::now();
    GIZMO_GPU_ENSURE_ALL_FRESH();

    int n_ranks = 1, rank = 0;
    MPI_Comm_size(comm, &n_ranks);
    MPI_Comm_rank(comm, &rank);

    const double gamma_val = (double)GAMMA_DEFAULT;
    const double u_floor   = std::max(1.0e-12, (double)All.MinEgySpec);
#ifdef DIVBCLEANING_DEDNER
    const int    en_ded   = 1;
    const double par_sig  = (All.DivBcleanParabolicSigma  >= 0.0) ? (double)All.DivBcleanParabolicSigma  : 0.2;
    const double hyp_sig  = (All.DivBcleanHyperbolicSigma >  0.0) ? (double)All.DivBcleanHyperbolicSigma : 1.0;
#else
    const int    en_ded   = 0;
    const double par_sig  = 0.2;
    const double hyp_sig  = 1.0;
#endif

    /* 1. Strictly O(N_core) collective bounds, displacement, and CFL estimate */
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
        const double rho = (double)CellP[i].Density / a0_3;
        const double vol = m / rho;
        const double h   = std::max(1.0e-30, (double)P[i].KernelRadius * a0_e);
        const double u   = std::max(u_floor, (double)CellP[i].InternalEnergy);
        const double Bx  = ((double)CellP[i].B[0] * a0_e) / vol;
        const double By  = ((double)CellP[i].B[1] * a0_e) / vol;
        const double Bz  = ((double)CellP[i].B[2] * a0_e) / vol;
        const double B2  = Bx * Bx + By * By + Bz * Bz;
        const double cf  = sqrt(std::max(1.0e-30, gamma_val * (gamma_val - 1.0) * u + B2 / rho));
        double rx0 = (double)P[i].Pos[0] - x_c0[0], ry0 = (double)P[i].Pos[1] - x_c0[1], rz0 = (double)P[i].Pos[2] - x_c0[2];
        mhd_wrap_delta(rx0, ry0, rz0);
        const double vx  = ((double)P[i].Vel[0] - v_c0[0]) * inv_a0 + H0_e * (a0_e * rx0);
        const double vy  = ((double)P[i].Vel[1] - v_c0[1]) * inv_a0 + H0_e * (a0_e * ry0);
        const double vz  = ((double)P[i].Vel[2] - v_c0[2]) * inv_a0 + H0_e * (a0_e * rz0);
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

    int loc_ic[2]  = {n_core_gas_loc, loc_bad};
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
    const double glob_max_rate    = std::max(glob_max3[1], hyp_sig * glob_max3[2] / std::max(1.0e-30, glob_h_min));
    const double est_substeps     = dt_w * glob_max_rate / ML_MHD_HLLD_CFL;

    const bool try_hlld = (r_cut > 0.0 &&
                           n_core_glob <= ML_MHD_HLLD_MAX_CORE &&
                           glob_max_reldisp <= ML_MHD_HLLD_MAX_RELDISP &&
                           est_substeps <= (double)ML_MHD_HLLD_MAX_SUBSTEPS);

    g_mhd_stats.calls++;

    /* Populate local particle keys for key-verified commit */
    std::vector<MlParticleKey> loc_keys((size_t)n_core_gas_loc);
    for(int g = 0; g < n_core_gas_loc; g++) {
        const int i = core_gas_idx[g];
        loc_keys[(size_t)g] = MlParticleKey{(uint64_t)P[i].ID, (uint64_t)P[i].ID_child_number, (uint64_t)P[i].ID_generation};
    }

    /* Compact interior HLLD + Dedner + Powell GPU solver (single solve on rank 0 + Bcast) */
    if(try_hlld && (size_t)n_core_glob * sizeof(MhdGasWire) < (size_t)(std::numeric_limits<int>::max() / 2)) {
        std::vector<MhdGasWire> loc_core((size_t)n_core_gas_loc);
        for(int g = 0; g < n_core_gas_loc; g++) {
            const int i = core_gas_idx[g];
            MhdGasWire &w = loc_core[(size_t)g];
            w = MhdGasWire{};
            w.id         = (uint64_t)P[i].ID;
            w.child      = (uint64_t)P[i].ID_child_number;
            w.gen        = (uint64_t)P[i].ID_generation;
            w.owner_rank = rank;
            w.local_slot = g;
            w.mass       = (double)P[i].Mass;
            /* Keep geometry/mesh inputs (pos, h, psize, density, NV_T) in native comoving code units
             * so mhd_build_core_edges() -> compute_finitevol_faces() applies All.cf_atime^2 ONCE
             * (matching native GIZMO CRK/RSPH/Amax logic verbatim), then convert cell state to physical! */
            w.density    = (double)CellP[i].Density;
            w.h          = std::max(1.0e-30, (double)P[i].KernelRadius);
            w.psize      = std::max(1.0e-30, (double)P[i].Get_Particle_Size());
            w.u          = std::max(u_floor, (double)CellP[i].InternalEnergy);
            w.cnum       = (double)CellP[i].ConditionNumber;
            double rx_h = (double)P[i].Pos[0] - x_c0[0];
            double ry_h = (double)P[i].Pos[1] - x_c0[1];
            double rz_h = (double)P[i].Pos[2] - x_c0[2];
            if(is_comov) { mhd_wrap_delta(rx_h, ry_h, rz_h); }
            const double r_h[3] = {rx_h, ry_h, rz_h};
            for(int d = 0; d < 3; d++) {
                w.pos[d]      = (double)P[i].Pos[d];
                w.vel[d]      = is_comov ? (((double)P[i].Vel[d] - v_c0[d]) * inv_a0 + H0_e * (a0_e * r_h[d])) : (double)P[i].Vel[d];
                w.VB[d]       = (double)CellP[i].B[d] * a0_e;
                w.grad_rho[d] = (double)CellP[i].Gradients.Density[d] / a0_4;
                w.grad_P[d]   = (double)CellP[i].Gradients.Pressure[d] / a0_4;
                for(int k2 = 0; k2 < 3; k2++) {
                    w.grad_v[d * 3 + k2] = (double)CellP[i].Gradients.Velocity[d][k2] / a0_2
                                         + ((is_comov && d == k2) ? H0_e : 0.0);
                    w.grad_B[d * 3 + k2] = (double)CellP[i].Gradients.B[d][k2] / a0_3;
                }
#ifdef DIVBCLEANING_DEDNER
                w.grad_phi[d] = (double)CellP[i].Gradients.Phi[d] * inv_a0;
#endif
            }
#ifdef DIVBCLEANING_DEDNER
            w.phi_mass = (double)CellP[i].Phi;
#endif
            w.divB    = (double)CellP[i].divB / a0_3;
            w.nv_t[0] = (double)CellP[i].NV_T[0][0]; w.nv_t[1] = (double)CellP[i].NV_T[0][1]; w.nv_t[2] = (double)CellP[i].NV_T[0][2];
            w.nv_t[3] = (double)CellP[i].NV_T[1][1]; w.nv_t[4] = (double)CellP[i].NV_T[1][2]; w.nv_t[5] = (double)CellP[i].NV_T[2][2];
#if defined(KERNEL_CRK_FACES)
            for(int q = 0; q < 16; q++) { w.crk[q] = (double)CellP[i].Tensor_CRK_Face_Corrections[q]; }
#endif
        }

        std::vector<MhdGasWire> glob_core;
        if(n_ranks == 1) {
            glob_core = loc_core;
        } else {
            std::vector<int> rcnts((size_t)n_ranks, 0), rdispls((size_t)n_ranks, 0);
            int my_b = (int)(loc_core.size() * sizeof(MhdGasWire));
            MPI_Allgather(&my_b, 1, MPI_INT, rcnts.data(), 1, MPI_INT, comm);
            int tot_b = 0;
            for(int r = 0; r < n_ranks; r++) { rdispls[(size_t)r] = tot_b; tot_b += rcnts[(size_t)r]; }
            glob_core.resize((size_t)tot_b / sizeof(MhdGasWire));
            MPI_Allgatherv(loc_core.empty() ? nullptr : loc_core.data(), my_b, MPI_BYTE,
                           glob_core.empty() ? nullptr : glob_core.data(), rcnts.data(), rdispls.data(), MPI_BYTE, comm);
        }

        auto wire_lt = [](const MhdGasWire &a, const MhdGasWire &b) {
            if(a.id != b.id)       { return a.id < b.id; }
            if(a.child != b.child) { return a.child < b.child; }
            return a.gen < b.gen;
        };
        std::sort(glob_core.begin(), glob_core.end(), wire_lt);

        std::vector<MhdCoreOutWire> out_wires((size_t)n_core_glob);
        int hdr[3] = {0, 0, 0}; /* [ok, n_substeps, used_nn] */
        double max_divb = 0.0;
        double emag_tot = 0.0;
        std::vector<MhdCellState> cells;

        /* Check async Engine 1 published SO(3)-equivariant neural MHD operator when use_neural == true */
        bool have_nn = false;
        bool need_xval = false;
        MlMhdNormBox nb{};
        if(use_neural) {
            if(g_ml_mhd_ctx.op_id < 0) { (void)ml_op_mhd_init(); }
            (void)ml_engine_dag_poll();
            if(rank == 0) {
                for(int i = 0; i < n_core_glob; i++) {
                    const MhdGasWire &w = glob_core[(size_t)i];
                    const double vp = w.mass / std::max(1.0e-30, w.density / a0_3);
                    emag_tot += 0.5 * (w.VB[0]*w.VB[0] + w.VB[1]*w.VB[1] + w.VB[2]*w.VB[2]) / std::max(1.0e-30, vp);
                }
            }
            MPI_Bcast(&emag_tot, 1, MPI_DOUBLE, 0, comm);

            int hn_loc = 0;
            uint64_t pub_gen = 0ULL;
            if(rank == 0 && g_ml_mhd_ctx.op_id >= 0) {
                g_ml_mhd_ctx.release_lease();
                MlModelIdentity pid{};
                MhdExecSpace fg_ex{};
                if(ml_engine_get_published_identity(g_ml_mhd_ctx.op_id, 0, pid) &&
                   pid.generation > 0ULL && pid.generation != g_ml_mhd_ctx.rejected_gen &&
                   ml_engine_acquire_lease_pinned_raw(g_ml_mhd_ctx.op_id, 0, &fg_ex, pid,
                                                      g_ml_mhd_ctx.win_lease, false)) {
                    if(g_ml_mhd_ctx.win_lease.dev_params != nullptr &&
                       ml_mhd_unpack_norm_aux(g_ml_mhd_ctx.win_lease.host_aux, g_ml_mhd_ctx.win_lease.arch.n_aux, nb)) {
                        const bool em_ok = !(nb.train_emag_tot > 0.0 &&
                            std::fabs(emag_tot - nb.train_emag_tot) / nb.train_emag_tot > ML_MHD_EMAG_DRIFT);
                        if(em_ok) { hn_loc = 1; pub_gen = pid.generation; }
                    }
                    if(!hn_loc) { g_ml_mhd_ctx.release_lease(); }
                }
            }
            MPI_Bcast(&hn_loc,  1, MPI_INT, 0, comm);
            MPI_Bcast(&pub_gen, 1, MPI_UINT64_T, 0, comm);
            if(hn_loc) {
                MPI_Bcast(&nb, (int)sizeof(MlMhdNormBox), MPI_BYTE, 0, comm);
                if(pub_gen != g_ml_mhd_ctx.verified_gen) {
                    if(!ml_mhd_verify_new_gen_rmse_collective(comm, g_ml_mhd_ctx.win_lease, nb)) {
                        g_ml_mhd_ctx.rejected_gen   = pub_gen;
                        g_ml_mhd_ctx.published      = 0;
                        g_ml_mhd_ctx.validated_xwin = 0;
                        g_ml_mhd_ctx.release_lease();
                        hn_loc = 0;
                    } else {
                        g_ml_mhd_ctx.verified_gen   = pub_gen;
                        g_ml_mhd_ctx.validated_xwin = 0;
                    }
                }
            }
            if(hn_loc) {
                g_ml_mhd_ctx.norm      = nb;
                g_ml_mhd_ctx.published = 1;
                have_nn   = true;
                need_xval = (g_ml_mhd_ctx.validated_xwin == 0);
            } else {
                g_ml_mhd_ctx.published      = 0;
                g_ml_mhd_ctx.validated_xwin = 0;
            }
        }

        int xval_res[2] = {0, 1};
        double xval_rmse = 1.0;

        if(rank == 0) {
            cells.resize((size_t)n_core_glob);
            for(int i = 0; i < n_core_glob; i++) {
                const MhdGasWire &w = glob_core[(size_t)i];
                const double rho_phys = std::max(1.0e-30, w.density / a0_3);
                double px = w.pos[0], py = w.pos[1], pz = w.pos[2];
                if(is_comov) {
                    px -= x_c0[0]; py -= x_c0[1]; pz -= x_c0[2];
                    mhd_wrap_delta(px, py, pz);
                    px *= a0_e; py *= a0_e; pz *= a0_e;
                }
                MhdCellState &cs = cells[(size_t)i];
                cs.mass     = w.mass;
                cs.vol      = w.mass / rho_phys;
                cs.h        = w.h * a0_e;
                cs.u        = w.u;
                cs.pos      = {px, py, pz};
                cs.vel      = {w.vel[0], w.vel[1], w.vel[2]};
                cs.VB       = {w.VB[0],  w.VB[1],  w.VB[2]};
                cs.VPhi     = w.phi_mass / rho_phys;
                cs.divB     = w.divB;
                cs.grad_rho = {w.grad_rho[0], w.grad_rho[1], w.grad_rho[2]};
                cs.grad_P   = {w.grad_P[0],   w.grad_P[1],   w.grad_P[2]};
                cs.grad_vx  = {w.grad_v[0], w.grad_v[1], w.grad_v[2]};
                cs.grad_vy  = {w.grad_v[3], w.grad_v[4], w.grad_v[5]};
                cs.grad_vz  = {w.grad_v[6], w.grad_v[7], w.grad_v[8]};
                cs.grad_Bx  = {w.grad_B[0], w.grad_B[1], w.grad_B[2]};
                cs.grad_By  = {w.grad_B[3], w.grad_B[4], w.grad_B[5]};
                cs.grad_Bz  = {w.grad_B[6], w.grad_B[7], w.grad_B[8]};
                cs.grad_phi = {w.grad_phi[0], w.grad_phi[1], w.grad_phi[2]};
            }

            std::vector<MhdFaceEdge> edges;
            mhd_build_core_edges(glob_core, edges, a0_e);

            if(have_nn && !need_xval && g_ml_mhd_ctx.win_lease.active && g_ml_mhd_ctx.win_lease.dev_params) {
                /* Verified O(1) GPU SO(3)-equivariant neural MHD macro-step (skips 50-256 HLLD substeps!) */
                if(run_mhd_neural_gpu_interior(cells, edges, dt_w, gamma_val, u_floor, en_ded, par_sig, hyp_sig,
                                               g_ml_mhd_ctx.win_lease.dev_params, nb, max_divb, out_wires)) {
                    hdr[0] = 1;
                    hdr[1] = 1;
                    hdr[2] = 1;
                }
            }
            if(!hdr[0]) {
                int n_sub = 0;
                const bool ok0 = run_hlld_gpu_interior(cells, edges, dt_w, gamma_val, u_floor,
                                                       en_ded, par_sig, hyp_sig,
                                                       n_sub, max_divb, out_wires);
                hdr[0] = ok0 ? 1 : 0;
                hdr[1] = n_sub;
                hdr[2] = 0;
                if(ok0 && have_nn && need_xval && g_ml_mhd_ctx.win_lease.active && g_ml_mhd_ctx.win_lease.dev_params) {
                    std::vector<MhdCoreOutWire> nn_wires;
                    double nn_divb = 0.0;
                    xval_res[0] = 1;
                    xval_res[1] = 0;
                    if(run_mhd_neural_gpu_interior(cells, edges, dt_w, gamma_val, u_floor, en_ded, par_sig, hyp_sig,
                                                   g_ml_mhd_ctx.win_lease.dev_params, nb, nn_divb, nn_wires) &&
                       nn_wires.size() == out_wires.size()) {
                        double mse_vb = 0.0, mse_dv = 0.0, mse_du = 0.0, mse_phi = 0.0;
                        int nv_vb = 0, nv_dv = 0, nv_du = 0, nv_phi = 0;
                        int xval_fin = 1;
                        for(int i = 0; i < n_core_glob; i++) {
                            const MhdCellState &cs = cells[(size_t)i];
                            const double rho_i = cs.mass / std::max(1.0e-30, cs.vol);
                            const double cs2_i = gamma_val * (gamma_val - 1.0) * std::max(u_floor, cs.u);
                            const double B2_i  = v_n2(cs.VB) / std::max(1.0e-30, cs.vol * cs.vol);
                            const double cf_i  = sqrt(std::max(1.0e-30, cs2_i + B2_i / std::max(1.0e-30, rho_i)));
                            const double vb_sc = std::max(1.0e-30, sqrt(v_n2(cs.VB)));
                            const double u_sc  = std::max(u_floor, cs.u);
                            for(int d = 0; d < 3; d++) {
                                const double eb = (nn_wires[(size_t)i].VB[d] - out_wires[(size_t)i].VB[d]) / vb_sc;
                                const double ev = (nn_wires[(size_t)i].dv_mhd[d] - out_wires[(size_t)i].dv_mhd[d]) / cf_i;
                                if(!std::isfinite(eb) || !std::isfinite(ev)) { xval_fin = 0; break; }
                                mse_vb += eb * eb; nv_vb++;
                                mse_dv += ev * ev; nv_dv++;
                            }
                            const double eu = (nn_wires[(size_t)i].du_mhd - out_wires[(size_t)i].du_mhd) / u_sc;
                            if(!std::isfinite(eu)) { xval_fin = 0; break; }
                            mse_du += eu * eu; nv_du++;
                            if(en_ded) {
                                const double phi_sc = std::max(1.0e-30, std::max(std::fabs(out_wires[(size_t)i].phi_mass),
                                                                                 cf_i * rho_i * vb_sc));
                                const double ep = (nn_wires[(size_t)i].phi_mass - out_wires[(size_t)i].phi_mass) / phi_sc;
                                if(!std::isfinite(ep)) { xval_fin = 0; break; }
                                mse_phi += ep * ep; nv_phi++;
                            }
                        }
                        const double r_vb  = (nv_vb  > 0) ? sqrt(mse_vb  / (double)nv_vb)  : 1.0;
                        const double r_dv  = (nv_dv  > 0) ? sqrt(mse_dv  / (double)nv_dv)  : 1.0;
                        const double r_du  = (nv_du  > 0) ? sqrt(mse_du  / (double)nv_du)  : 1.0;
                        const double r_phi = (nv_phi > 0) ? sqrt(mse_phi / (double)nv_phi) : 0.0;
                        xval_rmse = std::max(std::max(r_vb, r_dv), std::max(r_du, r_phi));
                        if(xval_fin && std::isfinite(xval_rmse) && xval_rmse < ML_MHD_XVAL_TOL) { xval_res[1] = 1; }
                    }
                }
            }
        }
        g_ml_mhd_ctx.release_lease();
        if(n_ranks > 1) {
            MPI_Bcast(hdr, 3, MPI_INT, 0, comm);
            MPI_Bcast(&max_divb, 1, MPI_DOUBLE, 0, comm);
            MPI_Bcast(xval_res, 2, MPI_INT, 0, comm);
            MPI_Bcast(&xval_rmse, 1, MPI_DOUBLE, 0, comm);
            if(hdr[0]) {
                MPI_Bcast(out_wires.data(), (int)(out_wires.size() * sizeof(MhdCoreOutWire)), MPI_BYTE, 0, comm);
            }
        }
        if(xval_res[0]) {
            if(xval_res[1]) {
                g_ml_mhd_ctx.validated_xwin = 1;
                g_ml_mhd_ctx.last_val_rmse  = xval_rmse;
            } else {
                g_ml_mhd_ctx.rejected_gen   = g_ml_mhd_ctx.verified_gen;
                g_ml_mhd_ctx.published      = 0;
                g_ml_mhd_ctx.validated_xwin = 0;
            }
        }
        if(use_neural && hdr[0] && !hdr[2] && !have_nn) {
            ml_mhd_submit_async_dag_train(comm, topo_epoch, cells, out_wires, dt_w, gamma_val, u_floor, emag_tot);
        }

        if(hdr[0]) {
            res_out.valid          = true;
            res_out.used_hlld      = true;
            res_out.n_local_gas    = n_core_gas_loc;
            res_out.n_substeps     = hdr[1];
            res_out.max_divb_ratio = max_divb;
            res_out.v_tot_glob     = glob_v_tot;
            res_out.core_keys      = loc_keys;
            res_out.vb_new.assign((size_t)n_core_gas_loc * 3u, 0.0);
            res_out.phi_new.assign((size_t)n_core_gas_loc, 0.0);
            res_out.divb_new.assign((size_t)n_core_gas_loc, 0.0);
            res_out.dv_mhd.assign((size_t)n_core_gas_loc * 3u, 0.0);
            res_out.du_mhd.assign((size_t)n_core_gas_loc, 0.0);

            double dE_mag_loc = 0.0;
            for(int i = 0; i < n_core_glob; i++) {
                const MhdGasWire &w = glob_core[(size_t)i];
                if(w.owner_rank != rank) { continue; }
                const int slot = w.local_slot;
                const MhdCoreOutWire &ow = out_wires[(size_t)i];
                const double V0 = w.mass / std::max(1.0e-30, w.density);
                const double VB0_2 = w.VB[0] * w.VB[0] + w.VB[1] * w.VB[1] + w.VB[2] * w.VB[2];
                const double VB1_2 = ow.VB[0] * ow.VB[0] + ow.VB[1] * ow.VB[1] + ow.VB[2] * ow.VB[2];
                dE_mag_loc += 0.5 * (VB1_2 / std::max(1.0e-30, ow.vol_new) - VB0_2 / V0);

                for(int d = 0; d < 3; d++) {
                    res_out.vb_new[(size_t)slot * 3u + (size_t)d] = ow.VB[d] * inv_a1;
                    res_out.dv_mhd[(size_t)slot * 3u + (size_t)d] = ow.dv_mhd[d] * a1_e;
                }
                res_out.phi_new[(size_t)slot]  = ow.phi_mass;
                res_out.divb_new[(size_t)slot] = ow.divB * (a1_e * a1_e * a1_e);
                res_out.du_mhd[(size_t)slot]   = ow.du_mhd;
            }
            res_out.dE_mag_loc = dE_mag_loc;
            MPI_Allreduce(&dE_mag_loc, &res_out.dE_mag_glob, 1, MPI_DOUBLE, MPI_SUM, comm);

            if(hdr[2]) { g_mhd_stats.nn_calls++; }
            else       { g_mhd_stats.hlld_calls++; }
            g_mhd_stats.substeps_tot += (uint64_t)hdr[1];
            if(max_divb > g_mhd_stats.max_divb_seen) { g_mhd_stats.max_divb_seen = max_divb; }
            g_mhd_stats.eval_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return true;
        }
        if(!allow_orbital_induction) {
            g_mhd_stats.vetoes++;
            return false;
        }
    }

    /* Collective guard: NEVER branch before collectives on rank-local pointer core_pos_end! */
    const int loc_pos_ok = (n_core_gas_loc == 0 || core_pos_end != nullptr) ? 1 : 0;
    int glob_pos_ok = 0;
    MPI_Allreduce(&loc_pos_ok, &glob_pos_ok, 1, MPI_INT, MPI_LAND, comm);
    if(!allow_orbital_induction || !sp_gas.valid || !glob_pos_ok) {
        g_mhd_stats.vetoes++;
        return false;
    }

    double ez[3] = {disk_axis[0], disk_axis[1], disk_axis[2]};
    const double ez_n = sqrt(ez[0] * ez[0] + ez[1] * ez[1] + ez[2] * ez[2]);
    if(ez_n > 1.0e-12) { ez[0] /= ez_n; ez[1] /= ez_n; ez[2] /= ez_n; }
    else               { ez[0] = 0.0; ez[1] = 0.0; ez[2] = 1.0; }

    /* Collective global disk spin sign along disk_axis (never flipped per-particle) */
    double loc_lz = 0.0;
    for(int g = 0; g < n_core_gas_loc; g++) {
        const int i = core_gas_idx[g];
        double rx = (double)P[i].Pos[0] - x_c0[0];
        double ry = (double)P[i].Pos[1] - x_c0[1];
        double rz = (double)P[i].Pos[2] - x_c0[2];
        mhd_wrap_delta(rx, ry, rz);
        const double vx = (double)P[i].Vel[0] - v_c0[0];
        const double vy = (double)P[i].Vel[1] - v_c0[1];
        const double vz = (double)P[i].Vel[2] - v_c0[2];
        const double lx = ry * vz - rz * vy;
        const double ly = rz * vx - rx * vz;
        const double lz = rx * vy - ry * vx;
        loc_lz += (double)P[i].Mass * (lx * ez[0] + ly * ez[1] + lz * ez[2]);
    }
    double glob_lz = 0.0;
    MPI_Allreduce(&loc_lz, &glob_lz, 1, MPI_DOUBLE, MPI_SUM, comm);
    const double sgn_om_glob = (glob_lz >= 0.0) ? 1.0 : -1.0;

    res_out.core_keys = loc_keys;
    res_out.vb_new.assign((size_t)n_core_gas_loc * 3u, 0.0);
    res_out.phi_new.assign((size_t)n_core_gas_loc, 0.0);
    res_out.divb_new.assign((size_t)n_core_gas_loc, 0.0);

    int loc_ind_bad = 0;
    double dE_mag_loc = 0.0;

    /* Compute collective 24-shell azimuthally-averaged axisymmetric radial flux (m=0)
     * so secular Omega-winding acts on true axisymmetric radial flux while eccentric /
     * non-axisymmetric fluctuations use the exact bounded epicyclic integral sin(om*dt)/om. */
    constexpr int NS_MHD = 24;
    double loc_lr_min = 1.0e30, loc_lr_max = -1.0e30;
    const double r_eps = 1.0e-12 * std::max(1.0e-6, fabs(r_cut));
    for(int g = 0; g < n_core_gas_loc; g++) {
        const int i = core_gas_idx[g];
        double rx = (double)P[i].Pos[0] - x_c0[0];
        double ry = (double)P[i].Pos[1] - x_c0[1];
        double rz = (double)P[i].Pos[2] - x_c0[2];
        mhd_wrap_delta(rx, ry, rz);
        const double z0 = rx * ez[0] + ry * ez[1] + rz * ez[2];
        const double R0 = sqrt(std::max(0.0, (rx - z0 * ez[0]) * (rx - z0 * ez[0]) +
                                             (ry - z0 * ez[1]) * (ry - z0 * ez[1]) +
                                             (rz - z0 * ez[2]) * (rz - z0 * ez[2])));
        if(R0 > r_eps) {
            const double lr = log(R0);
            if(lr < loc_lr_min) { loc_lr_min = lr; }
            if(lr > loc_lr_max) { loc_lr_max = lr; }
        }
    }
    double glob_lr_min = 1.0e30, glob_lr_max = -1.0e30;
    MPI_Allreduce(&loc_lr_min, &glob_lr_min, 1, MPI_DOUBLE, MPI_MIN, comm);
    MPI_Allreduce(&loc_lr_max, &glob_lr_max, 1, MPI_DOUBLE, MPI_MAX, comm);
    if(!(glob_lr_max > glob_lr_min + 1.0e-6)) { glob_lr_max = glob_lr_min + 1.0; }
    const double inv_dlr = (double)NS_MHD / (glob_lr_max - glob_lr_min);

    double loc_sh[NS_MHD * 3]  = {0.0};
    double glob_sh[NS_MHD * 3] = {0.0};
    for(int g = 0; g < n_core_gas_loc; g++) {
        const int i = core_gas_idx[g];
        double rx = (double)P[i].Pos[0] - x_c0[0];
        double ry = (double)P[i].Pos[1] - x_c0[1];
        double rz = (double)P[i].Pos[2] - x_c0[2];
        mhd_wrap_delta(rx, ry, rz);
        const double z0 = rx * ez[0] + ry * ez[1] + rz * ez[2];
        const double R0x = rx - z0 * ez[0], R0y = ry - z0 * ez[1], R0z = rz - z0 * ez[2];
        const double R0 = sqrt(std::max(0.0, R0x * R0x + R0y * R0y + R0z * R0z));
        if(R0 <= r_eps) { continue; }
        int b = (int)floor((log(R0) - glob_lr_min) * inv_dlr);
        if(b < 0) { b = 0; } else if(b >= NS_MHD) { b = NS_MHD - 1; }
        const double bx = (double)CellP[i].B[0] * a0_e, by = (double)CellP[i].B[1] * a0_e, bz = (double)CellP[i].B[2] * a0_e;
        const double vbr = (bx * R0x + by * R0y + bz * R0z) / R0;
        const double vbm = sqrt(bx * bx + by * by + bz * bz);
        loc_sh[b * 3 + 0] += vbr;
        loc_sh[b * 3 + 1] += vbm;
        loc_sh[b * 3 + 2] += 1.0;
    }
    MPI_Allreduce(loc_sh, glob_sh, NS_MHD * 3, MPI_DOUBLE, MPI_SUM, comm);

    double sh_vbr_mean[NS_MHD], sh_vbm_mean[NS_MHD];
    for(int b = 0; b < NS_MHD; b++) {
        const double cnt = glob_sh[b * 3 + 2];
        sh_vbr_mean[b] = (cnt > 0.0) ? (glob_sh[b * 3 + 0] / cnt) : 0.0;
        sh_vbm_mean[b] = (cnt > 0.0) ? (glob_sh[b * 3 + 1] / cnt) : 0.0;
    }

    if(n_core_gas_loc > 0) {
        const MhdExecSpace exec{};
        /* [0..2]=x0, [3..5]=v0, [6..8]=x1, [9..11]=VB0, [12]=vol0, [13]=h, [14]=u0, [15]=phi_mass, [16]=mass,
         * [17]=shell_vbr_mean, [18]=shell_vbm_mean */
        Kokkos::View<double *[19], MhdExecSpace> d_in("ml_mhd_ind_in", (size_t)n_core_gas_loc);
        Kokkos::View<double *[5],  MhdExecSpace> d_out("ml_mhd_ind_out", (size_t)n_core_gas_loc);
        auto h_in  = Kokkos::create_mirror_view(d_in);
        auto h_out = Kokkos::create_mirror_view(d_out);

        for(int g = 0; g < n_core_gas_loc; g++) {
            const int i = core_gas_idx[g];
            const double m   = (double)P[i].Mass;
            const double rho = std::max(1.0e-30, (double)CellP[i].Density);
            double r0x = (double)P[i].Pos[0] - x_c0[0];
            double r0y = (double)P[i].Pos[1] - x_c0[1];
            double r0z = (double)P[i].Pos[2] - x_c0[2];
            mhd_wrap_delta(r0x, r0y, r0z);
            const double z0  = r0x * ez[0] + r0y * ez[1] + r0z * ez[2];
            const double R0  = sqrt(std::max(0.0, (r0x - z0 * ez[0]) * (r0x - z0 * ez[0]) +
                                                  (r0y - z0 * ez[1]) * (r0y - z0 * ez[1]) +
                                                  (r0z - z0 * ez[2]) * (r0z - z0 * ez[2])));
            int bs = (R0 > r_eps) ? (int)floor((log(R0) - glob_lr_min) * inv_dlr) : 0;
            if(bs < 0) { bs = 0; } else if(bs >= NS_MHD) { bs = NS_MHD - 1; }

            const double r0px = a0_e * r0x, r0py = a0_e * r0y, r0pz = a0_e * r0z;
            double r1x = core_pos_end[g * 3 + 0] - x_c1[0];
            double r1y = core_pos_end[g * 3 + 1] - x_c1[1];
            double r1z = core_pos_end[g * 3 + 2] - x_c1[2];
            mhd_wrap_delta(r1x, r1y, r1z);
            h_in(g, 0)  = r0px;
            h_in(g, 1)  = r0py;
            h_in(g, 2)  = r0pz;
            h_in(g, 3)  = ((double)P[i].Vel[0] - v_c0[0]) * inv_a0 + H0_e * r0px;
            h_in(g, 4)  = ((double)P[i].Vel[1] - v_c0[1]) * inv_a0 + H0_e * r0py;
            h_in(g, 5)  = ((double)P[i].Vel[2] - v_c0[2]) * inv_a0 + H0_e * r0pz;
            h_in(g, 6)  = a1_e * r1x;
            h_in(g, 7)  = a1_e * r1y;
            h_in(g, 8)  = a1_e * r1z;
            h_in(g, 9)  = (double)CellP[i].B[0] * a0_e;
            h_in(g, 10) = (double)CellP[i].B[1] * a0_e;
            h_in(g, 11) = (double)CellP[i].B[2] * a0_e;
            h_in(g, 12) = (m / rho) * a0_3;
            h_in(g, 13) = std::max(1.0e-30, (double)P[i].KernelRadius * a0_e);
            h_in(g, 14) = std::max(u_floor, core_u_end ? core_u_end[g] : (double)CellP[i].InternalEnergy);
#ifdef DIVBCLEANING_DEDNER
            h_in(g, 15) = (double)CellP[i].Phi;
#else
            h_in(g, 15) = 0.0;
#endif
            h_in(g, 16) = m;
            h_in(g, 17) = sh_vbr_mean[bs];
            h_in(g, 18) = sh_vbm_mean[bs];
            /* Preserve CellP[i].divB from t0 (never invent 0.0); refreshed post-commit */
            res_out.divb_new[(size_t)g] = (double)CellP[i].divB;
        }
        Kokkos::deep_copy(exec, d_in, h_in);

        const double ez0 = ez[0], ez1 = ez[1], ez2 = ez[2];
        const MlSsMonopoleSpline sp = sp_gas;
        const double shear_max = ML_MHD_SHEAR_AMP_MAX;

        Kokkos::parallel_reduce("ml_mhd_orbital_induct",
            Kokkos::RangePolicy<MhdExecSpace>(exec, 0, n_core_gas_loc),
            KOKKOS_LAMBDA(const int g, int &bad_acc) {
                const double r0x = d_in(g, 0), r0y = d_in(g, 1), r0z = d_in(g, 2);
                const double r1x = d_in(g, 6), r1y = d_in(g, 7), r1z = d_in(g, 8);
                const double B0x = d_in(g, 9), B0y = d_in(g, 10), B0z = d_in(g, 11);
                const double vol = d_in(g, 12);
                const double hi  = d_in(g, 13);
                const double ui  = d_in(g, 14);
                const double ph0 = d_in(g, 15);
                const double mi  = d_in(g, 16);
                const double vbr_ax = d_in(g, 17);
                const double vbm_ax = d_in(g, 18);

                const double z0  = r0x * ez0 + r0y * ez1 + r0z * ez2;
                const double z1  = r1x * ez0 + r1y * ez1 + r1z * ez2;
                const double R0x = r0x - z0 * ez0, R0y = r0y - z0 * ez1, R0z = r0z - z0 * ez2;
                const double R1x = r1x - z1 * ez0, R1y = r1y - z1 * ez1, R1z = r1z - z1 * ez2;
                const double R0  = sqrt(R0x * R0x + R0y * R0y + R0z * R0z);
                const double R1  = sqrt(R1x * R1x + R1y * R1y + R1z * R1z);

                /* Fail closed on magnetically dominated cells everywhere (including on/near axis):
                 * beta < 1.0 => Emag0 = 0.5 * |VB0|^2 / V > Pgas0 * V = (gamma-1) * m * u */
                const double VB0_mag2 = B0x * B0x + B0y * B0y + B0z * B0z;
                const double Emag0 = 0.5 * VB0_mag2 / vol;
                const double Pgas0_V = (gamma_val - 1.0) * mi * ui;
                if(Emag0 > 1.0 * Pgas0_V) {
                    bad_acc += 1;
                }

                double B1x = B0x, B1y = B0y, B1z = B0z;
                if(R0 > r_eps && R1 > r_eps) {
                    const double er0x = R0x / R0, er0y = R0y / R0, er0z = R0z / R0;
                    const double er1x = R1x / R1, er1y = R1y / R1, er1z = R1z / R1;
                    const double ep0x = ez1 * er0z - ez2 * er0y;
                    const double ep0y = ez2 * er0x - ez0 * er0z;
                    const double ep0z = ez0 * er0y - ez1 * er0x;
                    const double ep1x = ez1 * er1z - ez2 * er1y;
                    const double ep1y = ez2 * er1x - ez0 * er1z;
                    const double ep1z = ez0 * er1y - ez1 * er1x;

                    const double VBr0 = B0x * er0x + B0y * er0y + B0z * er0z;
                    const double VBp0 = B0x * ep0x + B0y * ep0y + B0z * ep0z;
                    const double VBz0 = B0x * ez0  + B0y * ez1  + B0z * ez2;

                    /* Midpoint cylindrical radius R_mid for spline differential rotation shear */
                    const double R_mid = mhd_fmax(0.5 * (R0 + R1), r_eps);
                    double phi_sp = 0.0, dphi_dr = 0.0, d2phi_dr2 = 0.0;
                    ml_ss_spline_eval_dev(sp, R_mid, phi_sp, dphi_dr, d2phi_dr2);
                    const double om2 = mhd_fmax(0.0, dphi_dr / R_mid);
                    const double om  = sqrt(om2);
                    double shear_mag = 0.0;
                    if(om > 1.0e-30) {
                        shear_mag = (R_mid * d2phi_dr2 - dphi_dr) / (2.0 * R_mid * om);
                    }
                    const double sgn_om = sgn_om_glob;

                    /* Exact split: secular m=0 axisymmetric winding + bounded epicyclic m!=0 integral */
                    const double dVBp_sec  = sgn_om * shear_mag * dt_w * vbr_ax;
                    const double eff_dt_fl = (om > 1.0e-30) ? (sin(om * dt_w) / om) : dt_w;
                    const double dVBp_fluc = sgn_om * shear_mag * eff_dt_fl * (VBr0 - vbr_ax);

                    if(vbm_ax > 1.0e-30 && fabs(dVBp_sec) > shear_max * vbm_ax) {
                        bad_acc += 1;
                    }

                    const double VBp1 = VBp0 + dVBp_sec + dVBp_fluc;
                    B1x = VBr0 * er1x + VBp1 * ep1x + VBz0 * ez0;
                    B1y = VBr0 * er1y + VBp1 * ep1y + VBz0 * ez1;
                    B1z = VBr0 * er1z + VBp1 * ep1z + VBz0 * ez2;
                }

                /* Dedner parabolic damping using runtime All.DivBcleanParabolicSigma/HyperbolicSigma */
                const double rho = mi / vol;
                const double B2  = (B1x * B1x + B1y * B1y + B1z * B1z) / (vol * vol);
                const double cf  = sqrt(mhd_fmax(1.0e-30, gamma_val * (gamma_val - 1.0) * ui + B2 / rho));
                const double c_h_i = hyp_sig * cf;
                const double damp = exp(-mhd_fmin(50.0, par_sig * c_h_i * dt_w / hi));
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
            res_out.vb_new[(size_t)g * 3u + 0u] = h_out(g, 0) * inv_a1;
            res_out.vb_new[(size_t)g * 3u + 1u] = h_out(g, 1) * inv_a1;
            res_out.vb_new[(size_t)g * 3u + 2u] = h_out(g, 2) * inv_a1;
            res_out.phi_new[(size_t)g]          = h_out(g, 3);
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

double ml_op_mhd_compute_crosscut_demag_collective(MPI_Comm comm,
                                                   const int *p_idx, int ng,
                                                   const MlMhdWindowResult *mhd_res,
                                                   const double *cc_mhd_b_glob,
                                                   double v_gas_committed_glob,
                                                   double rho_scale)
{
    double loc_de = 0.0;
    const double rs = (std::isfinite(rho_scale) && rho_scale > 0.0) ? rho_scale : 1.0;
    if(cc_mhd_b_glob && v_gas_committed_glob > 0.0 && ng > 0) {
        const bool any_cc = (cc_mhd_b_glob[0] != 0.0 || cc_mhd_b_glob[1] != 0.0 || cc_mhd_b_glob[2] != 0.0);
        if(any_cc) {
            const double inv_v = 1.0 / v_gas_committed_glob;
            const bool has_res = (mhd_res && mhd_res->valid && mhd_res->n_local_gas == ng);
            for(int g = 0; g < ng; g++) {
                const int i = p_idx[g];
                if(i < 0 || i >= N_gas || P[i].Type != 0 || !(CellP[i].Density > 0.0)) { continue; }
                const double vol = (double)P[i].Mass / ((double)CellP[i].Density * rs);
                const double w   = vol * inv_v;
                double b0[3], b1[3];
                for(int d = 0; d < 3; d++) {
                    b0[d] = has_res ? mhd_res->vb_new[(size_t)g * 3u + (size_t)d] : (double)CellP[i].B[d];
                    b1[d] = b0[d] + w * cc_mhd_b_glob[d];
                }
                const double b0_sq = b0[0]*b0[0] + b0[1]*b0[1] + b0[2]*b0[2];
                const double b1_sq = b1[0]*b1[0] + b1[1]*b1[1] + b1[2]*b1[2];
                loc_de += 0.5 * (b1_sq - b0_sq) / std::max(1.0e-30, vol);
            }
        }
    }
    double glob_de = 0.0;
    MPI_Allreduce(&loc_de, &glob_de, 1, MPI_DOUBLE, MPI_SUM, comm);
    return glob_de;
}

bool ml_op_mhd_apply_window_commit(const int *p_idx, int ng,
                                   const MlMhdWindowResult *mhd_res,
                                   const double *cc_mhd_b_glob,
                                   double v_gas_committed_glob)
{
    if(!mhd_res || !mhd_res->valid) { return false; }
    if(mhd_res->n_local_gas != ng || (int)mhd_res->core_keys.size() != ng) { return false; }

    /* Pre-validate EVERY key and finite value BEFORE mutating any CellP state (no partial writes) */
    for(int g = 0; g < ng; g++) {
        const int i = p_idx[g];
        if(i < 0 || i >= N_gas || P[i].Type != 0) { return false; }
        const MlParticleKey &ek = mhd_res->core_keys[(size_t)g];
        if((uint64_t)P[i].ID != ek.id || (uint64_t)P[i].ID_child_number != ek.id_child ||
           (uint64_t)P[i].ID_generation != ek.id_gen) {
            return false;
        }
        for(int d = 0; d < 3; d++) {
            if(!std::isfinite(mhd_res->vb_new[(size_t)g * 3u + (size_t)d])) { return false; }
        }
        if(!std::isfinite(mhd_res->divb_new[(size_t)g])) { return false; }
#ifdef DIVBCLEANING_DEDNER
        if(!std::isfinite(mhd_res->phi_new[(size_t)g])) { return false; }
#endif
    }

    for(int g = 0; g < ng; g++) {
        const int i = p_idx[g];
        for(int d = 0; d < 3; d++) {
            const double vb = mhd_res->vb_new[(size_t)g * 3u + (size_t)d];
            CellP[i].B[d]     = (MyDouble)vb;
            CellP[i].BPred[d] = (MyDouble)vb;
            CellP[i].DtB[d]   = 0;
#ifdef DIVBCLEANING_DEDNER
            CellP[i].DtB_PhiCorr[d] = 0;
#endif
        }
        CellP[i].divB = (MyFloat)mhd_res->divb_new[(size_t)g];
#ifdef DIVBCLEANING_DEDNER
        const double ph = mhd_res->phi_new[(size_t)g];
        CellP[i].Phi     = (MyDouble)ph;
        CellP[i].PhiPred = (MyDouble)ph;
        CellP[i].DtPhi   = 0;
#endif
    }

    /* Apply harvested cross-cut exterior MFM magnetic flux volume-weighted across core cells
     * (single-owner face accounting: cross-cut faces are excluded from interior HLLD). */
    if(cc_mhd_b_glob && v_gas_committed_glob > 0.0 && ng > 0) {
        const bool any_cc = (cc_mhd_b_glob[0] != 0.0 || cc_mhd_b_glob[1] != 0.0 ||
                             cc_mhd_b_glob[2] != 0.0 || cc_mhd_b_glob[3] != 0.0);
        if(any_cc) {
            const double inv_v = 1.0 / v_gas_committed_glob;
            for(int g = 0; g < ng; g++) {
                const int i = p_idx[g];
                if(!(CellP[i].Density > 0.0)) { continue; }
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

void ml_op_mhd_replay_crosscut_recovery(const int *p_idx, int ng,
                                        const double *cc_mhd_rec_glob,
                                        double v_gas_rec_glob)
{
    if(!cc_mhd_rec_glob || !(v_gas_rec_glob > 0.0) || ng <= 0) { return; }
    const bool any_cc = (cc_mhd_rec_glob[0] != 0.0 || cc_mhd_rec_glob[1] != 0.0 ||
                         cc_mhd_rec_glob[2] != 0.0 || cc_mhd_rec_glob[3] != 0.0);
    if(!any_cc) { return; }
    const double inv_v = 1.0 / v_gas_rec_glob;
    for(int g = 0; g < ng; g++) {
        const int i = p_idx[g];
        if(i < 0 || i >= N_gas || P[i].Type != 0 || !(CellP[i].Density > 0.0)) { continue; }
        const double w = ((double)P[i].Mass / (double)CellP[i].Density) * inv_v;
        for(int d = 0; d < 3; d++) {
            if(std::isfinite(cc_mhd_rec_glob[d])) {
                CellP[i].B[d]     += (MyDouble)(w * cc_mhd_rec_glob[d]);
                CellP[i].BPred[d] += (MyDouble)(w * cc_mhd_rec_glob[d]);
            }
        }
#ifdef DIVBCLEANING_DEDNER
        if(std::isfinite(cc_mhd_rec_glob[3])) {
            CellP[i].Phi     += (MyDouble)(w * cc_mhd_rec_glob[3]);
            CellP[i].PhiPred += (MyDouble)(w * cc_mhd_rec_glob[3]);
        }
#endif
    }
}

#endif /* ML_SUPERSTEP && MAGNETIC && !GIZMO_ML_STANDALONE_TEST */
