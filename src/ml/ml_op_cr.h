/* ============================================================================
 * Thin Engine 1 Neural Multi-Hop Warm-Start Adapter for Full-Spectrum CR
 * (`src/ml/ml_op_cr.{h,cc}`)
 *
 * Wraps the standalone strictly classical GPU-resident Mimetic D^T W D
 * Cosmic-Ray Schur-PCG solver (`src/eos/cosmic_ray_fluid/cr_implicit_schur.{h,cc}`).
 *
 * - Classical controls (mode == 3 / use_neural == false): passes hooks = nullptr
 *   into cr_implicit_schur_solve_window_collective() with ZERO ML overhead.
 * - Neural mode (mode == 1 / use_neural == true): computes 1/2/4-hop damped
 *   Jacobi field-aligned diffusive features directly on the assembled Mimetic
 *   CSR graph on device, trains a compact 12 -> 24 -> 24 -> 1 Engine 1 MLP
 *   (937 params, coop-warp L1 fast path), and warm-starts PCG under an exact
 *   per-bin GPU SPD residual guard (r2_warm < r2_cold) so accuracy is preserved
 *   to exact 1e-7 PCG tolerance on every window.
 * ============================================================================ */

#ifndef GIZMO_ML_OP_CR_H
#define GIZMO_ML_OP_CR_H

#include <stdint.h>
#include <stddef.h>
#include <vector>
#include <mpi.h>

#if defined(ML_SUPERSTEP) && defined(COSMIC_RAY_FLUID) && !defined(GIZMO_ML_STANDALONE_TEST)

#include "../eos/cosmic_ray_fluid/cr_implicit_schur.h"
#include "ml_superstep.h"

using MlCrWindowResult = CrImplicitWindowResult;

enum MlCrVetoReason : int {
    ML_CR_VETO_NONE          = CR_IMP_VETO_NONE,
    ML_CR_VETO_DT_OR_COMOV   = CR_IMP_VETO_DT_OR_COMOV,
    ML_CR_VETO_FENCE_OR_RHO  = CR_IMP_VETO_FENCE_OR_RHO,
    ML_CR_VETO_MAX_CORE      = CR_IMP_VETO_MAX_CORE,
    ML_CR_VETO_STRANG1       = CR_IMP_VETO_STRANG1,
    ML_CR_VETO_PCR_RATIO     = CR_IMP_VETO_PCR_RATIO,
    ML_CR_VETO_PCR_IMPULSE   = CR_IMP_VETO_PCR_IMPULSE,
    ML_CR_VETO_PCG_BREAKDOWN = CR_IMP_VETO_PCG_BREAKDOWN,
    ML_CR_VETO_PCG_NOCONV    = CR_IMP_VETO_PCG_NOCONV,
    ML_CR_VETO_DONOR_UNSET   = CR_IMP_VETO_DONOR_UNSET,
    ML_CR_VETO_DONOR_BIND    = CR_IMP_VETO_DONOR_BIND,
    ML_CR_VETO_NEG_OUTPUT    = CR_IMP_VETO_NEG_OUTPUT,
    ML_CR_VETO_STRANG2       = CR_IMP_VETO_STRANG2,
    ML_CR_VETO_NONSLAB_COMP  = CR_IMP_VETO_NONSLAB_COMP
};

/* Lifecycle & diagnostics */
bool ml_op_cr_init(void);
void ml_op_cr_reset_stats(void);
void ml_op_cr_finalize(void);
void ml_op_cr_get_stats(uint64_t *calls, uint64_t *vetoes, uint64_t *pcg_iters_tot,
                        double *max_rel_res_seen, double *eval_ms, int *last_veto_reason,
                        uint64_t *warm_bins_tot = nullptr, uint64_t *sum_pcg_iters_tot = nullptr,
                        int *published_out = nullptr, int *xval_out = nullptr,
                        double *val_rmse_out = nullptr, double *train_ms_out = nullptr);

/* Collective pre-projection full-spectrum CR super-step solve.
 * Delegates to standalone classical cr_implicit_schur_solve_window_collective(),
 * attaching Engine 1 neural warm-start hooks only when use_neural == true. */
bool ml_op_cr_solve_window_collective(MPI_Comm comm,
                                      double dt_w,
                                      const int *core_gas_idx, int n_core_gas_loc,
                                      const double *core_rho_end,
                                      const double *v_com,
                                      MlCrWindowResult &res_out,
                                      double a0 = 1.0,
                                      double a1 = 1.0,
                                      double H_mid = 0.0,
                                      bool use_neural = false,
                                      uint64_t topo_epoch = 1ULL);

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
                                 const double *e_cr_committed_glob,
                                 const double *n_cr_committed_glob = nullptr);

/* Strictly MPI-free, key-verified, member-only commit helper. */
bool ml_op_cr_apply_window_commit(const int *p_idx, int ng,
                                  const MlCrWindowResult *cr_res,
                                  const MlCrossCutKey *cc_keys, int n_cc_keys,
                                  const double *cc_cell_e_glob,
                                  const double *cc_cell_n_glob,
                                  const double *cr_e_cross_bin_glob,
                                  const double *cr_n_cross_bin_glob,
                                  double m_gas_committed_glob,
                                  const double *e_cr_committed_glob,
                                  const double *n_cr_committed_glob = nullptr);

/* Strictly MPI-free recovery helper replaying cross-cut CR energy & number credits. */
bool ml_op_cr_replay_crosscut_recovery(const int *p_idx, int ng,
                                       int n_bins,
                                       const double *cr_e_rec_glob,
                                       const double *cr_n_rec_glob,
                                       double m_gas_rec_glob,
                                       const double *e_cr_rec_glob,
                                       const double *n_cr_rec_glob = nullptr);

#endif /* ML_SUPERSTEP && COSMIC_RAY_FLUID && !GIZMO_ML_STANDALONE_TEST */

#endif /* GIZMO_ML_OP_CR_H */
