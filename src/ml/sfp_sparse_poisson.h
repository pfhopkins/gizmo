/* Sparse Poisson-Aware Smooth Field Patches (ML_SFP_SPARSE_POISSON / ML_SFP_SPARSE_SHADOW).
 *
 * Unified SSOT companion to L0 (ML_SHARED_FIELD_PATCHES, 0.20*h_soft) targeting
 * sparse d_nn >> h_soft collisionless regions where discrete N-body tidal
 * tensors have O(50%-350%) Poisson shot noise.
 *
 * Runs strictly AFTER L0 on L0-unpatched eligible targets (never touching L0
 * anchors or interiors). Uses Huber-IRLS curl-free Ridge-Phi_3 (19 params,
 * GravAccel-only, K_fit=24 + K_hold=8 = 32 anchors, N_min=64) with:
 *   - All-source Barnes-Hut octree clump pre-gate (Nodes[], active+inactive+foreign LET),
 *   - Dual-shifted 8x8x8 sub-voxel overdensity + 3D directional support pre-gate,
 *   - Empirical noise + spatial-coherence + untrimmed-outlier + Potential holdout gate.
 *
 * Selectable modes (compile-time):
 *   - ML_SHARED_FIELD_PATCHES alone:           L0 dense-cluster tier only (0.20*h_soft).
 *   - + ML_SFP_SPARSE_POISSON:                 Union of L0 + live sparse S1 tier (2h..512h).
 *   - + ML_SFP_SPARSE_SHADOW (without POISSON): L0 + read-only S1 shadow replay (exact same
 *     selection/fit/gates at raw primary-walk boundary, zero force modification).
 */
#ifndef GIZMO_ML_SFP_SPARSE_POISSON_H
#define GIZMO_ML_SFP_SPARSE_POISSON_H

#include <vector>

bool ml_sfp_sparse_should_skip_step(int n_act_hint);
void ml_sfp_sparse_select(const std::vector<int> &candidates, unsigned char *processed_flag, bool throttle_checked = false);
int  ml_sfp_sparse_fit_and_fill(unsigned char *processed_flag);
void ml_sfp_sparse_post_finalize(void);
void ml_sfp_sparse_release_device_pools(void);
void ml_sfp_sparse_finalize(void);

#endif /* GIZMO_ML_SFP_SPARSE_POISSON_H */
