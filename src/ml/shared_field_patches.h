/* Shared Softened-Field Spatial Patches (GRAVITY_SHARED_FIELD_PATCHES).
 *
 * Rank-local, zero-particle_data-overhead gravity tree-walk accelerator for
 * dense collisionless regions (e.g. star clusters, galactic nuclei, cusps).
 *
 * Groups active collisionless targets (Types 1..4) on each rank into Eulerian
 * cubes of width 0.20 * h_soft, walks 8 fit + 2 holdout anchors via GIZMO's
 * exact unchanged GPU/CPU gravity tree walk, fits a 34-parameter curl-free
 * quartic scalar potential Phi_4(x) to (GravAccel, TidalTensor) with exact
 * self-tidal / self-potential corrections, verifies accuracy on the 2 holdout
 * anchors (falling back cleanly to exact walks on any rejected patch), and
 * synthesizes (GravAccel, TidalTensor, Potential) for all remaining patch
 * members with zero timestep, feedback-clock, or FOF changes.
 */
#ifndef GIZMO_GRAVITY_SHARED_FIELD_PATCHES_H
#define GIZMO_GRAVITY_SHARED_FIELD_PATCHES_H

void ml_sfp_select_and_mask(unsigned char *processed_flag);
int  ml_sfp_fit_and_fill(unsigned char *processed_flag);
void ml_sfp_record_fallback_time(double dt_sec);
void ml_sfp_post_finalize(void);
void ml_sfp_release_device_pools(void);
void ml_sfp_finalize(void);
#if defined(ADAPTIVE_GRAVSOFT_FORGAS) && !defined(ADAPTIVE_GRAVSOFT_FORALL)
bool ml_sfp_eval_ags_gas_near_zeta_host(int target_idx, double da_zeta[3], double dj_zeta[3]);
void ml_sfp_eval_ags_gas_near_zeta_batch(const int *target_indices, int n_targets,
                                         double *da_zeta_out, double *dj_zeta_out,
                                         uint8_t *ok_out);
#endif

#endif /* GIZMO_GRAVITY_SHARED_FIELD_PATCHES_H */
