#ifndef GIZMO_ML_OP_RT_H
#define GIZMO_ML_OP_RT_H

/* ============================================================================
 * GIZMO-ML General On-The-Fly Radiation-Matter & Photoionization Operator
 * (`src/ml/ml_op_rt.{h,cc}`)
 *
 * Strictly problem-agnostic and IC-agnostic (ZERO spatial, orbital, or disk
 * features). Operates ONLY on local physical state:
 *   (log rho, log T, log n_phot_ion, log dt, ne0, HI0) -> (d_HII, d_ne)
 * plus general multi-band M1 radiation-matter coupling for super-stepping.
 *
 * Supports TWO clean, composable execution modes with 0 bytes in P[]/CellP[]:
 *  1. Standalone GPU-native mode (`MLRtOpMode = 1` in params.txt, default 0):
 *     Replaces cell-by-cell native `rt_update_chemistry()` in place on GPU via
 *     Engine 1 (`ml_op_rt_6d`), compacting OOD cells back to exact native RT
 *     chemistry with held-out RMSE certification and online drift retraining.
 *  2. Composable Super-Step mode (`ml_op_rt_eval_superstep_batch`):
 *     Advances interior gas multi-band M1 radiation state (`Rad_E_gamma`,
 *     `Rad_Flux`, `Rad_Kappa`, `ET`) across a coarse super-step window `dt_w`
 *     with exact cross-cut `Kind::Radiation` ledger closure.
 * ============================================================================ */

#include <mpi.h>
#include <stdint.h>

#ifdef ML_NEURAL_POTENTIAL

extern int g_ml_rt_op_mode_param;

void ml_op_rt_set_mode(int mode);
int  ml_op_rt_get_mode(void);
bool ml_op_rt_init(void);
void ml_op_rt_reset_published(void);
void ml_op_rt_finalize(void);

#ifdef RADTRANSFER
bool ml_op_rt_standalone_compile_supported(void);
bool ml_op_rt_standalone_enabled(void);

/* Collective pre-step training / OOD-drift check (MUST be called by ALL ranks
 * before any rank returns early on n_active == 0 to guarantee zero MPI deadlock). */
void ml_op_rt_prepare_standalone_step(const int *h_indices, int n_active);

/* Rank-local GPU evaluation: updates in-distribution cells on device and compacts
 * OOD cell indices into d_map[0..*n_ood_out-1] for exact native fallback. */
bool ml_op_rt_apply_standalone_device(int *d_map, int n_active, int *n_ood_out);

/* Rank-local host OpenMP evaluation + OOD compaction into h_indices[0..*n_ood_out-1]. */
bool ml_op_rt_apply_standalone_host(int *h_indices, int n_active, int *n_ood_out);

/* Composable super-step multi-band M1 radiation-matter update across dt_w (strictly MPI-free!):
 * applies cross-cut per-band photon ledger credits (rad_e_cross_band[N_RT_FREQ_BINS])
 * conservatively across interior gas cells using pre-reduced global core gas mass m_gas_glob,
 * and advances local absorption/emission/Eddington state via Strang substeps. */
bool ml_op_rt_eval_superstep_batch(const int *p_idx, int ng, double dt_w,
                                   const double *rad_e_cross_band,
                                   double m_gas_glob,
                                   double *du_rad_out);
#endif /* RADTRANSFER */

#endif /* ML_NEURAL_POTENTIAL */

#endif /* GIZMO_ML_OP_RT_H */
