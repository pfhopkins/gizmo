/* ============================================================================
 * GIZMO-ML General Geometry-Agnostic 3D Learned Core-Flow Super-Stepper
 * (`src/ml/ml_op_core_flow.{h,cc}`)
 *
 * Strictly geometry- and IC-agnostic 3D multiphysics super-stepping operator
 * with ZERO central-BH, axisymmetry, or thin-disk assumptions. Built natively
 * on Engine 1 (`ml_engine.{h,cc}`) async idle-GPU DAG training and Engine 2
 * (`ml_deploy_engine.{h,cc}`) transaction/conservation contracts, with 0 bytes
 * added to `particle_data` / `gas_cell_data`.
 *
 * Physics-factorized Engine 1 operators (both strictly <= ML_MAX_ONLINE_SAMPLE_STRIDE=16):
 *   1. `cf_kin_3d`    (9 -> 16 -> 16 -> 6, 534 params, stride=16, 4 pocket slots):
 *      SO(3)-equivariant, Galilean-invariant 3D position + velocity residual
 *      expressed in each member's intrinsic local orthonormal frame R_i
 *      (explicitly handling rank-0 rest, rank-1 axial/radial collapse/outflow,
 *      and rank-2 general 3D turbulent flows).
 *   2. `cf_thermo_3d` (10 -> 16 -> 16 -> 2, 482 params, stride=13, 4 pocket slots):
 *      3D gas internal-energy & density residual beyond the exact SSOT
 *      adiabatic + Strang-split cooling baseline (zero double-counting).
 *
 * Supports all 3 comparison modes through one unified interface:
 *   - mode == 1: Engine 1 async-trained SO(3)-equivariant neural residual (O(1) GPU)
 *   - mode == 2: Classical GPU local self-gravity + pressure-gradient KDK sub-stepper
 *   - mode == 3: Classical zero-residual O(1) kinematic + Strang-cooling predictor
 * ============================================================================ */

#ifndef GIZMO_ML_OP_CORE_FLOW_H
#define GIZMO_ML_OP_CORE_FLOW_H

#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <mpi.h>
#include <vector>

#ifdef ML_NEURAL_POTENTIAL
#include "ml_engine.h"
#include "ml_deploy_engine.h"

constexpr int ML_CF_MAX_POCKETS = 16;
constexpr int ML_CF_KIN_IN      = 9;
constexpr int ML_CF_KIN_H       = 16;
constexpr int ML_CF_KIN_OUT     = 6;
constexpr int ML_CF_TH_IN       = 10;
constexpr int ML_CF_TH_H             = 16;
constexpr int ML_CF_TH_OUT           = 2;
constexpr int ML_CF_AUX_COUNT        = 32;
constexpr int ML_CF_MAX_MEMBERS      = 2048;
/* Shared SSOT jump & Mode 2 Heun-KDK substep budget so 1x, 2x, and 4x recovery refinements are
 * all executable across the entire admitted <=12-bin (2^12 = 4096 local steps) CoreFlow range! */
constexpr int ML_CF_MAX_JUMP_BINS    = 12;
constexpr int ML_CF_MAX_KDK_BASE_SUB = (1 << ML_CF_MAX_JUMP_BINS); /* 4096 */
constexpr int ML_CF_MAX_KDK_REF_MULT = 4;
constexpr int ML_CF_MAX_KDK_REF_SUB  = ML_CF_MAX_KDK_BASE_SUB * ML_CF_MAX_KDK_REF_MULT; /* 16384 */

/* Per-member opening multiphysics state gathered across ranks for a compact 3D pocket. */
struct MlCfMemberState {
    MlParticleKey key{};
    double x[3]      = {0.0, 0.0, 0.0};
    double v[3]      = {0.0, 0.0, 0.0};
    double a_grav[3] = {0.0, 0.0, 0.0};
    double a_hyd[3]  = {0.0, 0.0, 0.0};
    double mass      = 0.0;
    double rho       = 0.0;
    double u         = 0.0;
    double h             = 0.0;
    double h_kernel      = 0.0; /* raw P[i].KernelRadius for gas (used with h_soft_floor for endpoint AGS softening) */
    double h_kern_min    = 0.0; /* native All.MinKernelRadius lower bound for gas */
    double h_kern_max    = 0.0; /* native All.MaxKernelRadius upper bound for gas */
    double h_soft_floor  = 0.0; /* native All.ForceSoftening[ptype] softening kernel floor */
    double h_soft_cap    = 0.0; /* native gas_adaptive_softening_upper_limit() hard cap (0 = uncapped) */
    double eps_grav      = 0.0; /* Plummer-equivalent gravity softening; <=0 falls back to h in kernels (cf_build_member_state sets ForceSoftening_KernelRadius/2.8) */
    double dtu_hyd       = 0.0; /* per-cell hydro thermal rate (entropy-switched when ENERGY_ENTROPY_SWITCH_IS_ACTIVE) */
    double dtu_hyd_raw   = 0.0; /* raw conservative MFM hydro energy rate (pre-cooling) */
    double etot_hyd_rate = 0.0; /* exact conserved lab-frame MFM total-energy flux rate per unit mass: dtu_hyd_raw + a_hyd.(VelPred/cf_atime) */
    int    has_etot_hyd_rate = 0; /* 1 when etot_hyd_rate was reconstructed with native hydro_toplevel.cc VelPred */
    double cs        = 0.0;
    double gamma_eos = 0.0; /* per-cell native EOS adiabatic index CellP[i].gamma_eos_value() (<=1 falls back to meta.gamma_gas) */
    double ne            = 0.0;
    double fmol_h2       = -1.0; /* opening MolecularMassFraction when COOL_MOLECFRAC_NONEQM active */
    double fmol_h2_neut  = -1.0; /* opening MolecularMassFraction_perNeutralH when COOL_MOLECFRAC_NONEQM active */
    double Z_met         = 0.0;
    double ags_zeta      = 0.0; /* native P[i].AGS_zeta when ADAPTIVE_GRAVSOFT_FORGAS/FORALL active */
    double dt_loc        = 0.0;
    int    ptype         = 0;
    int    ags_sym_mask  = 0;   /* bitmask of neighbor types using ADAPTIVE_GRAVSOFT_SYMMETRIZE_FORCE_BY_AVERAGING */
    int    ags_zeta_mask = 0;   /* bitmask of neighbor types eligible for grav_ags_zeta_pair_corr (independent of averaging!) */
    int    is_gas        = 0;
    int    is_bndry  = 0; /* 1 if gas member sits within exterior hydro kernel + edge-drift reach of membership sphere (copied POD struct, not raw P[]) */
};

/* Shared COM-frame conserved hydro boundary power rate per unit mass (SSOT across opening
 * energy gate, Mode 2 boundary forcing, and closing trapezoidal reconciliation).
 * Native hydro_toplevel.cc:227 subtracts (VelPred / cf_atime) when converting total-energy flux
 * to DtInternalEnergy; reconstructing etot_hyd_rate = DtInternalEnergy_raw + a_hyd.(VelPred/cf_atime)
 * guarantees exact machine-precision cancellation over ALL internal MFM faces (i,j) in Omega x Omega
 * even when committed P[i].Vel != predicted CellP[i].VelPred. */
static KOKKOS_INLINE_FUNCTION double ml_cf_com_bndry_power_rate(const MlCfMemberState &m,
                                                                double vc0, double vc1, double vc2)
{
    if(m.has_etot_hyd_rate != 0) {
        return m.etot_hyd_rate - (m.a_hyd[0]*vc0 + m.a_hyd[1]*vc1 + m.a_hyd[2]*vc2);
    }
    return m.dtu_hyd_raw +
           m.a_hyd[0]*(m.v[0] - vc0) + m.a_hyd[1]*(m.v[1] - vc1) + m.a_hyd[2]*(m.v[2] - vc2);
}

/* Shared endpoint gas KernelRadius update (SSOT between commit and gravitational work gate). */
static KOKKOS_INLINE_FUNCTION double ml_cf_evolved_kernel_radius(double h0, double rho0, double rho1,
                                                                 double h_min = 0.0, double h_max = 0.0)
{
    if(!(h0 > 0.0) || !(rho0 > 1.0e-30) || !(rho1 > 1.0e-30)) {return h0;}
    const double s  = cbrt(rho0 / rho1);
    const double sc = (s < 0.5) ? 0.5 : ((s > 2.0) ? 2.0 : s);
    double h1 = h0 * sc;
    if(h_min > 0.0 && h1 < h_min) {h1 = h_min;}
    if(h_max > 0.0 && h1 > h_max) {h1 = h_max;}
    return h1;
}

/* Native gas AGS_zeta radius-eligibility predicate (SSOT matching gradient_functions.h:1232-1235:
 * zeta vanishes unless h sits strictly inside (ForceSoftening[0], gas_adaptive_softening_upper_limit)
 * AND strictly inside (1.001 * MinKernelRadius, 0.999 * MaxKernelRadius)). */
static KOKKOS_INLINE_FUNCTION bool ml_cf_gas_ags_zeta_radius_eligible(double h,
                                                                      double h_soft_floor,
                                                                      double h_soft_cap,
                                                                      double h_kern_min,
                                                                      double h_kern_max)
{
    if(!(h > 0.0))                                        {return false;}
    if(h_soft_floor > 0.0 && !(h > h_soft_floor))         {return false;}
    if(h_soft_cap   > 0.0 && !(h < h_soft_cap))           {return false;}
    if(h_kern_min   > 0.0 && !(h > 1.001 * h_kern_min))   {return false;}
    if(h_kern_max   > 0.0 && !(h < 0.999 * h_kern_max))   {return false;}
    return true;
}

/* Shared endpoint gravitational softening kernel radii (separate target & source matching
 * native grav_target_select_soft_and_zeta vs ForceSoftening_KernelRadius in forcetree.cc:3723)
 * AND native per-member AGS zeta eligibility rule (matching gradient_finalize_ags_zeta_impl):
 * cap evolved radius at h_soft_cap for both source and target, apply h_soft_floor ONLY to the
 * target softening (never to the source softening), keep nonzero zeta ONLY when evolved radius
 * satisfies ml_cf_gas_ags_zeta_radius_eligible(), and flag ineligible -> eligible transitions
 * where opening zeta=0 cannot reconstruct endpoint zeta. */
static KOKKOS_INLINE_FUNCTION void ml_cf_evolved_grav_soft_and_zeta(const MlCfMemberState &m,
                                                                    double rho_now,
                                                                    double &hg_tgt_out,
                                                                    double &zeta_out,
                                                                    bool *capped_to_free_out = nullptr,
                                                                    double *hg_src_out = nullptr)
{
    const double hi0 = (m.h > 1.0e-6) ? m.h : 1.0e-6;
    const double hg0 = 2.8 * ((m.eps_grav > 0.0) ? m.eps_grav : hi0);
    const double flr = (m.h_soft_floor > 0.0) ? m.h_soft_floor : 0.0;
    const double cap = (m.h_soft_cap > 0.0) ? m.h_soft_cap : 0.0;
    if(capped_to_free_out) {*capped_to_free_out = false;}
    if(m.is_gas && m.ags_zeta_mask != 0 && rho_now > 1.0e-30 && m.rho > 1.0e-30) {
        const double hk0 = (m.h_kernel > 0.0) ? m.h_kernel : hg0;
        const double hk1 = ml_cf_evolved_kernel_radius(hk0, m.rho, rho_now, m.h_kern_min, m.h_kern_max);
        const bool free0 = ml_cf_gas_ags_zeta_radius_eligible(hk0, flr, cap, m.h_kern_min, m.h_kern_max);
        const bool free1 = ml_cf_gas_ags_zeta_radius_eligible(hk1, flr, cap, m.h_kern_min, m.h_kern_max);
        const double h_src = (cap > 0.0 && hk1 > cap) ? cap : hk1;
        double h_tgt = h_src;
        if(flr > 0.0 && h_tgt < flr) {h_tgt = flr;}
        hg_tgt_out = h_tgt;
        if(hg_src_out) {*hg_src_out = h_src;}
        if(free1) {
            zeta_out = free0 ? m.ags_zeta : 0.0;
            if(!free0 && capped_to_free_out) {*capped_to_free_out = true;}
        } else {
            zeta_out = 0.0;
        }
        return;
    }
    const double h_chk = (m.is_gas && m.h_kernel > 0.0) ? m.h_kernel : hg0;
    const bool free_s  = m.is_gas
                         ? ml_cf_gas_ags_zeta_radius_eligible(h_chk, flr, cap, m.h_kern_min, m.h_kern_max)
                         : ((flr <= 0.0 || hg0 > flr) && (cap <= 0.0 || hg0 < cap));
    const double h_src = (cap > 0.0 && hg0 > cap) ? cap : hg0;
    double h_tgt = h_src;
    if(flr > 0.0 && h_tgt < flr) {h_tgt = flr;}
    hg_tgt_out = h_tgt;
    if(hg_src_out) {*hg_src_out = h_src;}
    zeta_out = (m.ags_zeta_mask != 0 && free_s) ? m.ags_zeta : 0.0;
}

static KOKKOS_INLINE_FUNCTION double ml_cf_evolved_grav_soft_kernel(const MlCfMemberState &m, double rho1_opt)
{
    double hg = 0.0, z_unused = 0.0;
    ml_cf_evolved_grav_soft_and_zeta(m, rho1_opt, hg, z_unused);
    return hg;
}

/* Shared member length scale (SSOT for tau_dyn, feature scaling, and OOD position cap):
 * Gas always uses its particle size h; collisionless members with h=0 fall back to the
 * gravitational softening kernel 2.8*eps_grav (never inflating gas caps or using v*dt_w). */
static KOKKOS_INLINE_FUNCTION double ml_cf_member_length(const MlCfMemberState &m)
{
    if(m.is_gas) {return (m.h > 1.0e-12) ? m.h : 1.0e-12;}
    if(m.h > 1.0e-10) {return m.h;}
    const double soft_k = (m.eps_grav > 0.0) ? (2.8 * m.eps_grav) : 0.0;
    return (soft_k > 1.0e-12) ? soft_k : 1.0e-12;
}

/* Shared dynamically saturated kick interval dt_kick (SSOT across kinematic baseline,
 * adiabatic thermal baseline, Strang cooling baseline, calibration, and recovery). */
static KOKKOS_INLINE_FUNCTION double ml_cf_eval_dt_kick(const MlCfMemberState &m, double v_sc, double dt_w)
{
    const double hi   = ml_cf_member_length(m);
    const double dtl0 = (m.dt_loc > 0.0) ? m.dt_loc : (0.1 * dt_w);
    const double dtl  = (dtl0 > 1.0e-30) ? dtl0 : 1.0e-30;
    const double vden = ((m.cs + v_sc) > 1.0e-6) ? (m.cs + v_sc) : 1.0e-6;
    const double td0  = 0.5 * hi / vden;
    const double tdyn = (td0 > dtl) ? td0 : dtl;
    return tdyn * tanh(dt_w / tdyn);
}

/* Shared 2nd-order dynamically saturated Lagrangian kinematic baseline (SSOT across BOTH
 * calibration teaching residuals AND live GPU deployment so they can never drift apart). */
static KOKKOS_INLINE_FUNCTION void ml_cf_kinematic_baseline(const MlCfMemberState &m, double v_sc, double dt_w,
                                                            double &dtk_out, double xb[3], double vb[3])
{
    const double dtk = ml_cf_eval_dt_kick(m, v_sc, dt_w);
    dtk_out = dtk;
    for(int d = 0; d < 3; d++) {
        const double a0 = m.a_grav[d] + m.a_hyd[d];
        xb[d] = m.x[d] + m.v[d] * dt_w + 0.5 * a0 * dtk * dt_w;
        vb[d] = m.v[d] + a0 * dtk;
    }
}

/* Shared adiabatic thermal baseline (dtu_hyd already contains -P/rho * div(v) PdV work,
 * so no extra adiabatic compression factor is applied). */
static KOKKOS_INLINE_FUNCTION double ml_cf_thermal_baseline(double u0, double dtu_hyd,
                                                            double dtk, double u_min)
{
    const double u_base = ((u0 > u_min) ? u0 : u_min) + dtu_hyd * dtk;
    return (u_base > u_min) ? u_base : u_min;
}

/* Shared boundary-shell classifier (used identically by production discovery and unit tests):
 * Evaluates conservative max(r_seed, r_com) against membership sphere r_cut using the Galilean-
 * invariant closing-speed sum (v_mem_rel + v_col_rel) so opposing edge & collar flows are covered. */
static inline int ml_cf_classify_boundary_gas(double r_seed, double r_com, double H_i,
                                              double H_collar_max, double v_mem_rel,
                                              double v_col_rel, double dt_win, double r_cut)
{
    const double r_eff = (r_seed > r_com) ? r_seed : r_com;
    const double reach = ((H_i > H_collar_max) ? H_i : H_collar_max) + (v_mem_rel + v_col_rel) * dt_win;
    return (r_eff + reach >= r_cut) ? 1 : 0;
}

/* Per-member proposed endpoint state returned by ml_op_core_flow_propose_collective(). */
struct MlCfMemberOut {
    double x1[3]          = {0.0, 0.0, 0.0};
    double v1[3]          = {0.0, 0.0, 0.0};
    double u1             = 0.0;
    double rho1           = 0.0;
    double du_cool_signed = 0.0;
    int    ok             = 0;
};

/* Global pocket physical context passed to calibration & proposal routines. */
struct MlCfPocketMeta {
    int      pocket_slot   = 0;
    uint64_t cal_epoch     = 1ULL;
    double   x_com[3]      = {0.0, 0.0, 0.0};
    double   v_com[3]      = {0.0, 0.0, 0.0};
    double   a_com[3]      = {0.0, 0.0, 0.0};
    double   r_cut         = 1.0;
    double   gamma_gas     = 5.0 / 3.0;
    double   u_min         = 1.0e-12;
    double   G_const       = 1.0;
    double   box_L[3]      = {0.0, 0.0, 0.0}; /* >0 enables periodic minimum-image wrap per axis (hydro) */
    int      grav_periodic = 0;               /* 1 iff gravity is also periodic (BOX_PERIODIC && !GRAVITY_NOT_PERIODIC) */
    int      has_gas          = 0;
    int      has_bndry_collar = 0; /* 1 iff exterior gas collar exists (embedded pocket); 0 iff vacuum-isolated */
    int      has_face_torque  = 0; /* 1 iff native MFM face-resolved exterior torque tau_bndry_face was measured */
    double   tau_bndry_face[3]= {0.0, 0.0, 0.0}; /* exact face-resolved exterior MFM torque around x_com (0 internal faces!) */
    int      has_hermite_sinks = 0; /* 1 iff compact sink/few-body pocket uses 4th-order Hermite sub-cycling */
    int      use_cooling      = 0;
    int      use_rt        = 0;
};

/* Lifecycle & Engine 1 registration (registers cf_kin_3d and cf_thermo_3d). */
bool ml_op_core_flow_register_operators(MPI_Comm comm);
int  ml_op_core_flow_kin_op_id(void);
int  ml_op_core_flow_thermo_op_id(void);
void ml_op_core_flow_reset_pocket(int pocket_slot);
void ml_op_core_flow_finalize(void);
bool ml_op_core_flow_has_fatal_fence_fault(void);

/* Query whether pocket_slot has published Engine 1 models matching cal_epoch. */
bool ml_op_core_flow_is_ready(int pocket_slot, uint64_t cal_epoch, bool need_thermo);

/* Query current published Engine 1 model identities for kinematic and (optionally) thermal operators. */
bool ml_op_core_flow_get_published_ids(int pocket_slot, bool need_thermo,
                                       MlModelIdentity &kin_id_out,
                                       MlModelIdentity &th_id_out);

/* Online Self-Supervised Calibration Burst API:
 *   1. begin_calibration(): captures compact opening state at ti_open during native steps.
 *   2. finish_calibration_and_submit_async(): at ti_end > ti_open, matches surviving members by
 *      MlParticleKey, computes exact ground-truth residuals at exact elapsed `dt_cal_actual`
 *      against the identical deployment baseline `u_base`, and submits non-blocking async
 *      Engine 1 DAG chains (`ml_engine_dag_submit`) for `cf_kin_3d` and `cf_thermo_3d`. */
bool ml_op_core_flow_begin_calibration(MPI_Comm comm, int pocket_slot, uint64_t cal_epoch,
                                       int64_t ti_open, int64_t ti_target,
                                       const MlCfPocketMeta &meta,
                                       const MlCfMemberState *loc_members, int n_loc);

bool ml_op_core_flow_has_active_calibration(int pocket_slot, int64_t *ti_target_out = nullptr);
const std::vector<MlCfMemberState> *ml_op_core_flow_get_cal_open_all(int pocket_slot);
bool ml_op_core_flow_is_training_inflight(MPI_Comm comm, int pocket_slot);

bool ml_op_core_flow_finish_calibration_async(MPI_Comm comm, int pocket_slot,
                                              uint64_t topo_epoch,
                                              double dt_cal_actual,
                                              const MlCfMemberState *loc_end_members, int n_loc_end,
                                              const double *loc_u_base_end = nullptr);

/* Collective GPU-batched 3D core-flow proposal across all ranks for pocket_slot.
 * `loc_u_base_opt` (optional, size n_loc): precomputed SSOT cooling baseline u_base(dt_w) for gas
 * members (when nullptr, uses pure adiabatic baseline). `loc_duc_opt` carries corresponding cooling
 * energy loss so cooling is applied strictly ONCE (zero double-counting).
 * Returns true on all ranks if proposal is finite and within physical safety bounds. */
bool ml_op_core_flow_propose_collective(MPI_Comm comm, int mode,
                                        const MlCfPocketMeta &meta,
                                        double dt_w,
                                        const MlCfMemberState *loc_members, int n_loc,
                                        const double *loc_u_base_opt,
                                        const double *loc_duc_opt,
                                        MlCfMemberOut *loc_out,
                                        double *eval_ms_out = nullptr,
                                        double *signed_alpha_out = nullptr,
                                        double *rel_de_out = nullptr,
                                        int kdk_sub_mult = 1,
                                        const int *loc_pidx_opt = nullptr,
                                        double *loc_ne_out_opt = nullptr);

void ml_op_core_flow_get_stats(uint64_t *calls, uint64_t *cals, uint64_t *async_subs,
                               double *train_ms, double *eval_ms);

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
bool ml_op_core_flow_self_test_all(MPI_Comm comm);
#endif

#endif /* ML_NEURAL_POTENTIAL */
#endif /* GIZMO_ML_OP_CORE_FLOW_H */
