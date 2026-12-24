/* ============================================================================
 * GIZMO-ML Composable Multi-Band M1 Radiation-Transfer Super-Step Operator
 * (`src/ml/ml_op_rt.h`)
 *
 * Strictly IC-agnostic, MPI-free per-commit batch helper used by `ml_superstep`
 * when RADTRANSFER is compiled in:
 *   - Applies pre-reduced global cross-cut per-band photon energy ledger credits
 *     conservatively across committed core gas cells weighted by cell mass
 *     (fail-closed on any negative credit — zero silent clamping).
 *   - Zeroes stale pre-window `Dt_Rad_E_gamma` / `Dt_Rad_Flux`, synchronizes
 *     predicted fields (`Rad_E_gamma_Pred`, `Rad_Flux_Pred`), and refreshes
 *     Eddington tensors via `rt_eddington_update_calculation()` WITHOUT mutating
 *     post-projection velocity or internal energy.
 *
 * NOTE: `MLRtOpMode` is retained as a reserved runtime parameter (0 = Native).
 * Standalone replacement of the ~30-flop closed-form `rt_chem.cc` update is
 * intentionally disabled (standalone ML RT targets expensive multi-group /
 * non-equilibrium RT chemistry only).
 * ============================================================================ */

#ifndef GIZMO_ML_OP_RT_H
#define GIZMO_ML_OP_RT_H

#ifdef ML_NEURAL_POTENTIAL

/* Runtime parameter parsed in begrun.cc (0 = Native, reserved for future multi-group RT). */
extern int g_ml_rt_op_mode_param;

void ml_op_rt_set_mode(int mode);
bool ml_op_rt_init(void);
void ml_op_rt_finalize(void);
bool ml_op_rt_standalone_enabled(void);

#ifdef RADTRANSFER
/* Strictly MPI-free composable super-step multi-band M1 radiation commit helper:
 *   - `rad_e_cross_band_glob`: globally reduced per-band photon energy credits
 *     across the super-step window (may be nullptr if zero cross-cut credit).
 *   - `m_gas_committed_glob`: globally reduced mass of the committed core gas
 *     member set (so sum over all ranks of P[i].Mass / m_gas_committed_glob == 1).
 * Returns false (with zero state mutation) if any cell/band would become negative
 * or non-finite; otherwise applies credits, clears stale flux rates, syncs
 * predicted radiation fields, and refreshes Eddington tensors. */
bool ml_op_rt_eval_superstep_batch(const int *p_idx, int ng, double dt_w,
                                   const double *rad_e_cross_band_glob,
                                   double m_gas_committed_glob);
#endif /* RADTRANSFER */

#endif /* ML_NEURAL_POTENTIAL */

#endif /* GIZMO_ML_OP_RT_H */
