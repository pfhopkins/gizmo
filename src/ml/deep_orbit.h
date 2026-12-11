#ifndef GIZMO_ML_DEEP_ORBIT_H
#define GIZMO_ML_DEEP_ORBIT_H

#ifdef ML_DEEP_ORBIT

/* Called at the start of find_timesteps() before individual particle bins are assigned. */
void ml_deep_orbit_prepare_step(void);

/* Called inside find_timesteps() serial assignment loop for each active particle i
 * with its freshly computed native bin. Returns promoted bin (>0) or 0 if unchanged. */
int  ml_deep_orbit_maybe_promote_bin(int i, int native_bin);

/* True for members opening a deep-orbit window on this step (skips mode-0 half-kick). */
bool ml_deep_orbit_is_opening_member(int i);

/* True for members closing a deep-orbit window on this step (skips mode-1 half-kick). */
bool ml_deep_orbit_is_closing_member(int i);

/* Called right after do_first_halfstep_kick() in run.cc: runs private symplectic KDK
 * sub-integration in the fitted multi-center potentials and sets chord velocities. */
void ml_deep_orbit_open_windows(void);

/* Called right after drift in run.cc (before domain_Decomposition): restores v_end
 * for due windows and arms the closing-member mask for mode-1 kick suppression. */
void ml_deep_orbit_close_due_windows(void);

/* Called right before domain_Decomposition() in run.cc: if a window is still open
 * mid-flight (e.g. gas forced an intermediate domain decomp), cleanly sub-integrates
 * members to All.Ti_Current and closes the window before P[] is reordered/migrated. */
void ml_deep_orbit_before_domain_decomp(void);

/* Called right after domain_Decomposition() in run.cc: synchronizes closing-member
 * IDs across ranks if a window closed on this step and P[] was migrated. */
void ml_deep_orbit_after_domain_decomp(void);

/* Called at end of run in main.cc to print telemetry. */
void ml_deep_orbit_finalize(void);

#endif /* ML_DEEP_ORBIT */

#endif /* GIZMO_ML_DEEP_ORBIT_H */
