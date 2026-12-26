/* ============================================================================
 * GPU-Resident Batched Multi-Bin Mimetic Implicit Cosmic-Ray Super-Stepping
 * Operator (`src/ml/ml_op_cr.{h,cc}`)
 *
 * Strictly geometry- and IC-agnostic, 0 bytes added to P[]/CellP[], compiled
 * as GPU_OBJ (CUDA / HIP / OpenMP). Supports both single-bin COSMIC_RAY_FLUID
 * (N_CR_PARTICLE_BINS == 1) and full-spectrum CRFLUID_EVOLVE_SPECTRUM
 * (e.g., N_CR_PARTICLE_BINS == 19) using:
 *   1. True symmetric Strang half-steps (`dt_w / 2` forward before transport,
 *      reverse after transport) calling GIZMO's native `CR_cooling_and_losses`
 *      on local cell copies (exact Coulomb, hadronic, synchrotron, IC,
 *      Bremsstrahlung, secondary production, momentum-space bin-to-bin
 *      spectral evolution, native adiabatic compression/expansion, and
 *      streaming losses) + exact native streaming gas heating (`du_cr_heat`),
 *      with operator-difference adiabatic energy measurement (`dE_adiab_glob`);
 *   2. GPU-resident batched Mimetic D^T W D purely field-aligned (`k_perp = 0`)
 *      implicit transport over interior core-core faces on consistent start-of-
 *      window (`t0`) geometry matching `NV_T`, `KernelRadius`, and `Bfield`,
 *      with live native `CalculateAndAssign_CosmicRay_DiffusionAndStreamingCoefficients`,
 *      two-moment M1 Schur-complement diffusivity using the native effective
 *      M1 wave speed `max(MaxSignalVel, min(c_red, kappa/(10*L)))`,
 *      scale-invariant PCG (`1e-7`) convergence/breakdown checks, deterministic
 *      double-buffered Jacobi donor positivity scaling, and field-aligned M1
 *      flux reconstruction clipped to `c_red * E`;
 *   3. Fail-closed dynamical CR-pressure & velocity-impulse safeguard
 *      (`P_CR / P_th <= 0.50` using native EOS thermal pressure and
 *      `|grad P_CR / rho| * dt_w <= 0.15 * max(c_s, |v - v_com|)`), `CRShock` &
 *      `Sink_CR` discrete-event fences, non-slab compression fail-closed guard,
 *      comoving unit guard, pre-validated zero-partial-write commit, and exact
 *      boundary-cell energy + number cross-cut flux accounting.
 * ============================================================================ */

#ifndef GIZMO_ML_OP_CR_H
#define GIZMO_ML_OP_CR_H

#include <stdint.h>
#include <stddef.h>
#include <vector>
#include <mpi.h>

#if defined(ML_SUPERSTEP) && defined(COSMIC_RAY_FLUID) && !defined(GIZMO_ML_STANDALONE_TEST)

#include "ml_superstep.h"

struct MlCrWindowResult {
    bool                       valid          = false;
    int                        n_local_gas    = 0;
    int                        n_bins         = 0;
    int                        max_pcg_iters  = 0;
    double                     max_rel_res    = 0.0;
    double                     max_donor_bind = 0.0;
    double                     dE_cr_loc      = 0.0;
    double                     dE_cr_glob     = 0.0;
    double                     dE_adiab_glob  = 0.0;
    double                     dE_heat_glob   = 0.0;
    std::vector<MlParticleKey> core_keys;    /* [n_local_gas]: key-verified commit guard */
    std::vector<double>        cr_e_new;     /* [n_local_gas * n_bins]: evolved extensive CR energy */
    std::vector<double>        cr_n_new;     /* [n_local_gas * n_bins]: evolved CR number (SPECTRUM) */
    std::vector<double>        cr_f_new;     /* [n_local_gas * n_bins * 3]: evolved field-aligned M1 CR flux */
    std::vector<double>        du_cr_heat;   /* [n_local_gas]: specific gas heating from CR streaming */
};

enum MlCrVetoReason : int {
    ML_CR_VETO_NONE          = 0,
    ML_CR_VETO_DT_OR_COMOV   = 1,
    ML_CR_VETO_FENCE_OR_RHO  = 2,
    ML_CR_VETO_MAX_CORE      = 3,
    ML_CR_VETO_STRANG1       = 4,
    ML_CR_VETO_PCR_RATIO     = 5,
    ML_CR_VETO_PCR_IMPULSE   = 6,
    ML_CR_VETO_PCG_BREAKDOWN = 7,
    ML_CR_VETO_PCG_NOCONV    = 8,
    ML_CR_VETO_DONOR_UNSET   = 9,
    ML_CR_VETO_DONOR_BIND    = 10,
    ML_CR_VETO_NEG_OUTPUT    = 11,
    ML_CR_VETO_STRANG2       = 12,
    ML_CR_VETO_NONSLAB_COMP  = 13
};

/* Lifecycle & diagnostics */
void ml_op_cr_reset_stats(void);
void ml_op_cr_finalize(void);
void ml_op_cr_get_stats(uint64_t *calls, uint64_t *vetoes, uint64_t *pcg_iters_tot,
                        double *max_rel_res_seen, double *eval_ms, int *last_veto_reason);

/* Collective pre-projection full-spectrum CR super-step solve.
 * Uses consistent start-of-window (t0) geometry (Pos, h, NV_T, Bfield).
 * core_rho_end: optional [n_core_gas_loc] gas-operator end-of-window densities (if null, fails closed on |div v|*dt > 5%).
 * v_com: optional [3] core center-of-mass velocity for frame-invariant impulse check. */
bool ml_op_cr_solve_window_collective(MPI_Comm comm,
                                      double dt_w,
                                      const int *core_gas_idx, int n_core_gas_loc,
                                      const double *core_rho_end,
                                      const double *v_com,
                                      MlCrWindowResult &res_out,
                                      double a0 = 1.0,
                                      double a1 = 1.0,
                                      double H_mid = 0.0);

/* Pre-kick feasibility & full key/finiteness/per-cell-E+N-deficit pre-validation BEFORE any P/CellP write. */
bool ml_op_cr_prevalidate_commit(const int *p_idx, int ng,
                                 const MlCrWindowResult *cr_res,
                                 int n_bins,
                                 const MlCrossCutKey *cc_keys, int n_cc_keys,
                                 const double *cc_cell_e_glob,
                                 const double *cc_cell_n_glob,
                                 const double *cr_e_cross_bin_glob,
                                 const double *cr_n_cross_bin_glob,
                                 double m_gas_committed_glob,
                                 const double *e_cr_committed_glob);

/* Strictly MPI-free, key-verified, member-only commit helper.
 * Applies exact boundary-cell credits via sorted key-slot arrays when supplied,
 * falling back to conservative mass/energy-weighted core deposit if unmapped. */
bool ml_op_cr_apply_window_commit(const int *p_idx, int ng,
                                  const MlCrWindowResult *cr_res,
                                  const MlCrossCutKey *cc_keys, int n_cc_keys,
                                  const double *cc_cell_e_glob,
                                  const double *cc_cell_n_glob,
                                  const double *cr_e_cross_bin_glob,
                                  const double *cr_n_cross_bin_glob,
                                  double m_gas_committed_glob,
                                  const double *e_cr_committed_glob);

/* Strictly MPI-free recovery helper replaying cross-cut CR energy & number credits
 * after a mid-window abort. */
void ml_op_cr_replay_crosscut_recovery(const int *p_idx, int ng,
                                       int n_bins,
                                       const double *cr_e_rec_glob,
                                       const double *cr_n_rec_glob,
                                       double m_gas_rec_glob);

#endif /* ML_SUPERSTEP && COSMIC_RAY_FLUID && !GIZMO_ML_STANDALONE_TEST */

#endif /* GIZMO_ML_OP_CR_H */
