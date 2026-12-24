/* ============================================================================
 * GIZMO-ML Composable Multi-Band M1 Radiation Commit Helper (`src/ml/ml_op_rt.h`)
 *
 * Strictly IC-agnostic, MPI-free per-commit helper used by `ml_superstep` when
 * RADTRANSFER is compiled in:
 *   - Conservatively distributes pre-reduced global cross-cut per-band photon
 *     energy ledger credits across committed core gas cells:
 *       * positive credits (net inflow) weighted by cell mass `m_i / M_gas_glob`
 *       * negative credits (net outflow) weighted by cell photon energy
 *         `E_{i,b} / E_{glob,b}` so every cell stays strictly non-negative
 *         whenever total core band energy suffices (fail-closed otherwise).
 *   - Zeroes stale pre-window `Dt_Rad_E_gamma` / `Dt_Rad_Flux`, synchronizes
 *     predicted fields (`Rad_E_gamma_Pred`, `Rad_Flux_Pred`), and refreshes
 *     Eddington tensors via `rt_eddington_update_calculation()` without mutating
 *     post-projection velocity or internal energy.
 * ============================================================================ */

#ifndef GIZMO_ML_OP_RT_H
#define GIZMO_ML_OP_RT_H

#if defined(ML_NEURAL_POTENTIAL) && defined(RADTRANSFER)

/* Strictly MPI-free composable super-step multi-band M1 radiation commit helper.
 * Returns false (with zero cell state mutation) if any band credit is non-finite
 * or would drive any cell's photon energy negative. */
bool ml_op_rt_eval_superstep_batch(const int *p_idx, int ng,
                                   const double *rad_e_cross_band_glob,
                                   double m_gas_committed_glob,
                                   const double *e_rad_committed_glob);

#endif /* ML_NEURAL_POTENTIAL && RADTRANSFER */

#endif /* GIZMO_ML_OP_RT_H */
