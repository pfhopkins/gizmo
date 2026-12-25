/* ============================================================================
 * GPU-Resident Batched Multi-Bin Mimetic Implicit Cosmic-Ray Super-Stepping
 * Operator (`src/ml/ml_op_cr.{h,cc}`)
 *
 * Strictly geometry- and IC-agnostic, 0 bytes added to P[]/CellP[], compiled
 * as GPU_OBJ (CUDA / HIP / OpenMP). Supports both single-bin COSMIC_RAY_FLUID
 * (N_CR_PARTICLE_BINS == 1) and full-spectrum CRFLUID_EVOLVE_SPECTRUM
 * (e.g., N_CR_PARTICLE_BINS == 19) with zero edits to src/eos/cosmic_ray_fluid/.
 *
 * Strictly respects the Engine 2 member-only write-fence (never mutates
 * non-member exterior cells) and single-owner face accounting (interior
 * core-core faces owned here; cross-cut core-exterior faces owned exclusively
 * by native hydro + cross-cut CR flux ledger).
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
    std::vector<MlParticleKey> core_keys;    /* [n_local_gas]: key-verified commit guard */
    std::vector<double>        cr_e_new;     /* [n_local_gas * n_bins]: evolved extensive CR energy */
    std::vector<double>        cr_n_new;     /* [n_local_gas * n_bins]: evolved CR number (SPECTRUM) */
    std::vector<double>        cr_f_new;     /* [n_local_gas * n_bins * 3]: evolved M1 CR flux */
    std::vector<double>        du_cr_heat;   /* [n_local_gas]: specific gas heating from CR losses */
};

/* Lifecycle & diagnostics */
void ml_op_cr_reset_stats(void);
void ml_op_cr_finalize(void);
void ml_op_cr_get_stats(uint64_t *calls, uint64_t *vetoes, uint64_t *pcg_iters_tot,
                        double *max_rel_res_seen, double *eval_ms);

/* Collective pre-projection full-spectrum CR super-step solve.
 * Enforces CRShock & Sink_CR discrete-event fences, runs symmetric Strang
 * local losses + GPU batched Mimetic D^T W D implicit transport over interior
 * core-core faces (rank-0 deterministic solve + broadcast), and fails closed
 * on any positivity, causality, spectral-bound, or PCG convergence breach. */
bool ml_op_cr_solve_window_collective(MPI_Comm comm,
                                      double dt_w,
                                      const int *core_gas_idx, int n_core_gas_loc,
                                      MlCrWindowResult &res_out);

/* Pre-kick feasibility check for cross-cut CR energy credits. */
bool ml_op_cr_check_crosscut_feasible(int n_bins,
                                      const double *cr_e_cross_bin_glob,
                                      double m_gas_committed_glob,
                                      const double *e_cr_committed_glob);

/* Strictly MPI-free, key-verified, member-only commit helper. */
bool ml_op_cr_apply_window_commit(const int *p_idx, int ng,
                                  const MlCrWindowResult *cr_res,
                                  const double *cr_e_cross_bin_glob,
                                  double m_gas_committed_glob,
                                  const double *e_cr_committed_glob);

/* Strictly MPI-free recovery helper replaying cross-cut CR energy credits
 * after a mid-window abort. */
void ml_op_cr_replay_crosscut_recovery(const int *p_idx, int ng,
                                       int n_bins,
                                       const double *cr_e_rec_glob,
                                       double m_gas_rec_glob);

#endif /* ML_SUPERSTEP && COSMIC_RAY_FLUID && !GIZMO_ML_STANDALONE_TEST */

#endif /* GIZMO_ML_OP_CR_H */
