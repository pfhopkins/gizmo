/* Sparse Poisson-Aware Smooth Field Patches (ML_SFP_SPARSE_POISSON).
 *
 * Opt-in companion to L0 (ML_SHARED_FIELD_PATCHES, 0.20*h_soft) targeting
 * sparse d_nn >> h_soft collisionless regions where discrete N-body tidal
 * tensors have O(50%-350%) Poisson shot noise.
 *
 * Runs strictly AFTER L0 on L0-unpatched eligible targets (never touching L0
 * anchors or interiors). Uses Huber-IRLS curl-free Ridge-Phi_3 (19 params,
 * GravAccel-only, K_fit=24 + K_hold=8 = 32 anchors, N_min=64) with dual-shifted
 * 6x6x6 sub-voxel overdensity pre-gate, 3D directional support check, and
 * empirical noise + spatial-coherence + untrimmed-outlier holdout gate.
 */
#ifndef GIZMO_ML_SFP_SPARSE_POISSON_H
#define GIZMO_ML_SFP_SPARSE_POISSON_H

#include <vector>

void ml_sfp_sparse_select(const std::vector<int> &candidates, unsigned char *processed_flag);
int  ml_sfp_sparse_fit_and_fill(unsigned char *processed_flag);
void ml_sfp_sparse_post_finalize(void);
void ml_sfp_sparse_finalize(void);

#endif /* GIZMO_ML_SFP_SPARSE_POISSON_H */
