/* Read-only shadow occupancy & accuracy probe for Sparse Poisson-Aware
 * Smooth Field Patches (ML_SFP_SPARSE_SHADOW).
 *
 * Modifies ZERO particle state, ZERO forces, ZERO ProcessedFlag entries.
 * Measures:
 *   - S1 (same-step Ridge-Phi_3, K=24+8, N_min=64) rank-local active occupancy,
 *     acceptance rate, pre-gate rejections, and exhaustive ground-truth error
 *     across ALL skipped targets.
 *   - S2 (temporally cached Ridge-Phi_3 for low-occupancy deep rungs, age <= 0.1*tdyn)
 *     hit rate and exhaustive ground-truth error against live GIZMO forces.
 *   - Critical-rank (max across MPI ranks per call) recoverable primary walks.
 */
#ifndef GIZMO_ML_SFP_SPARSE_SHADOW_H
#define GIZMO_ML_SFP_SPARSE_SHADOW_H

void ml_sfp_sparse_shadow_probe(void);
void ml_sfp_sparse_shadow_finalize(void);

#endif /* GIZMO_ML_SFP_SPARSE_SHADOW_H */
