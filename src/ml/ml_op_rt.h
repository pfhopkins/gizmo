/* ============================================================================
 * GIZMO-ML Neural Warm-Start & Super-Step Adapter for Multi-Group M1 RT
 * (`src/ml/ml_op_rt.{h,cc}`)
 *
 * Thin Engine 1 ML adapter wrapping the standalone classical GPU-resident
 * implicit multi-group M1 Schur-PCG solver in `src/radiation/rt_implicit_schur.{h,cc}`.
 *
 * Strictly geometry- and IC-agnostic, 0 bytes added to P[]/CellP[], compiled
 * as GPU_OBJ (CUDA / HIP / OpenMP). Provides:
 *   - Engine 1 online-trained 12->24->24->1 multi-hop diffusive graph +
 *     Neumann-curvature neural Schur warm-start (`mode == 1`)
 *   - Classical Schur-PCG (`mode == 3`) and explicit multi-level FCT (`mode == 2`)
 *     delegated directly to `rt_implicit_solve_region_collective()`
 * ============================================================================ */

#ifndef GIZMO_ML_OP_RT_H
#define GIZMO_ML_OP_RT_H

#include <stdint.h>
#include <stddef.h>
#include <mpi.h>
#include <vector>

#if defined(ML_NEURAL_POTENTIAL) && defined(RADTRANSFER) && defined(RT_IMPLICIT_SCHUR_CORE)

#include "../radiation/rt_implicit_schur.h"

/* Alias preserving uniform super-step result payload with zero struct duplication. */
using MlRtWindowResult = RtImplicitRegionResult;

/* Lifecycle & Engine 1 registration (zero overhead when MLSuperstepMode == 0). */
bool ml_op_rt_init(void);
void ml_op_rt_reset_published(void);
void ml_op_rt_finalize(void);
bool ml_op_rt_serialize_restart_blob(std::vector<uint8_t> &out);
bool ml_op_rt_restore_restart_blob(const uint8_t *data, size_t len);
void ml_op_rt_get_stats(uint64_t *calls, uint64_t *substeps, uint64_t *cap_vetoes,
                        uint64_t *guard_fallbacks, double *train_ms, double *eval_ms);

/* Collective pre-proposal interior multi-group M1 RT + coupled thermochemistry solve.
 * Delegates the classical Schur-PCG / FCT physics engine to rt_implicit_solve_region_collective()
 * and attaches the Engine 1 multi-hop neural warm-start hooks when mode == 1. */
bool ml_op_rt_solve_window_collective(MPI_Comm comm, uint64_t topo_epoch,
                                      int mode, bool is_modeb, double dt_w,
                                      const double x_cut[3], double r_cut,
                                      const int *core_gas_idx, int n_core_gas_loc,
                                      const double *core_pos_end,
                                      const double *core_vel_end,
                                      const double *core_u_hydro_end,
                                      const int *core_src_idx, int n_core_src_loc,
                                      MlRtWindowResult &res_out);

/* Pre-kick feasibility check for cross-cut radiation energy credits. */
bool ml_op_rt_check_crosscut_feasible(int n_bands,
                                      const double *rad_e_cross_band_glob,
                                      double m_gas_committed_glob,
                                      const double *e_rad_committed_glob);

/* Strictly MPI-free commit helper applying evolved interior RT state plus cross-cut credits. */
bool ml_op_rt_apply_window_commit(const int *p_idx, int ng,
                                  const MlRtWindowResult *rt_res,
                                  const double *rad_e_cross_band_glob,
                                  double m_gas_committed_glob,
                                  const double *e_rad_committed_glob);

/* Backward-compatible wrapper applying cross-cut credits + Eddington refresh only. */
bool ml_op_rt_eval_superstep_batch(const int *p_idx, int ng,
                                   const double *rad_e_cross_band_glob,
                                   double m_gas_committed_glob,
                                   const double *e_rad_committed_glob);

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
bool ml_op_rt_self_test_all(MPI_Comm comm);
#endif

#endif /* ML_NEURAL_POTENTIAL && RADTRANSFER && RT_IMPLICIT_SCHUR_CORE */

#endif /* GIZMO_ML_OP_RT_H */
