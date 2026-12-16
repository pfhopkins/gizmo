/* Sparse Poisson-Aware Smooth Field Patches (GRAVITY_SFP_SPARSE_POISSON).
 *
 * Companion tier to dense softening-overlapping patches (GRAVITY_SHARED_FIELD_PATCHES)
 * targeting sparse d_nn > h_soft collisionless regions where discrete N-body tidal
 * tensors have large Poisson shot noise. Uses Huber-IRLS curl-free Ridge-Phi_3
 * (19 params, K_fit=24 + K_hold=8 = 32 anchors, N_min=64) in Kokkos::TeamPolicy
 * with shared ml_solvers.h Cholesky and an all-source device octree clump veto.
 */
#ifndef GIZMO_GRAVITY_SFP_SPARSE_POISSON_H
#define GIZMO_GRAVITY_SFP_SPARSE_POISSON_H

#include <vector>

bool ml_sfp_sparse_should_skip_step(int n_act_hint, bool l0_active = false);
void ml_sfp_sparse_select(const std::vector<int> &candidates, unsigned char *processed_flag,
                          bool throttle_checked = false, bool l0_active = false);
int  ml_sfp_sparse_fit_and_fill(unsigned char *processed_flag, double l0_fit_sec = 0.0);
void ml_sfp_sparse_post_finalize(void);
void ml_sfp_sparse_release_device_pools(void);
void ml_sfp_sparse_finalize(void);

#endif /* GIZMO_GRAVITY_SFP_SPARSE_POISSON_H */
