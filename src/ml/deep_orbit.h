#ifndef GIZMO_GRAVITY_DEEP_ORBIT_H
#define GIZMO_GRAVITY_DEEP_ORBIT_H

#ifdef GRAVITY_DEEP_ORBIT


/* Called at the start of find_timesteps() before individual particle bins are assigned. */
void ml_deep_orbit_prepare_step(double dt_displacement);

/* Called inside find_timesteps() serial assignment loop for each active particle i
 * with its freshly computed native bin. Returns promoted bin (>0) or 0 if unchanged. */
int  ml_deep_orbit_maybe_promote_bin(int i, int native_bin);

/* True for members opening a deep-orbit window on this step (skips mode-0 half-kick). */
bool ml_deep_orbit_is_opening_member(int i);

/* True for members closing a deep-orbit window on this step (skips mode-1 half-kick). */
bool ml_deep_orbit_is_closing_member(int i);

/* True when any deep-orbit member suppresses its gravity kick for this kick mode (0=open, 1=close). */
bool ml_deep_orbit_has_kick_suppression(int mode);

/* True if a deep-orbit window is currently in flight (used to defer periodic restarts & guard wakeups). */
bool ml_deep_orbit_is_window_open(void);

/* True if particle i is currently an in-flight deep-orbit member (guards AGS wakeups). */
bool ml_deep_orbit_is_inflight_member(int i);

/* Called right after do_first_halfstep_kick() in run.cc: runs private symplectic KDK
 * sub-integration in the fitted multi-center potentials, updates P[i].dp, and sets chord velocities. */
void ml_deep_orbit_open_windows(void);

/* Called right after drift in run.cc (before domain_Decomposition): restores v_end,
 * updates P[i].dp, and arms the closing-member mask for mode-1 kick suppression. */
void ml_deep_orbit_close_due_windows(void);

/* Called right after compute_grav_accelerations() in run.cc: applies the idempotent 2nd-order
 * trapezoidal closing COM half-kick once endpoint gravity is fresh (before any restart/snapshot). */
void ml_deep_orbit_apply_closing_com_kick(void);

/* Called in run.cc on every tree step (before domain_Decomposition / force_update_tree):
 * zeroes unconsumed carried P[i].dp when the tree is being rebuilt so dp is never double-applied. */
void ml_deep_orbit_on_tree_step(int tree_rebuilt);

/* Called AFTER gizmo_full_drift_to(All.Ti_Current) and BEFORE domain_Decomposition() in run.cc:
 * if a window is still open mid-flight, cleanly sub-integrates members to All.Ti_Current
 * (zero double-drift) and closes the window cleanly before P[] is migrated/reordered. */
void ml_deep_orbit_before_domain_decomp(void);

/* Called right after domain_Decomposition() in run.cc: synchronizes closing-member
 * full 3-tuple keys across ranks if a window closed on this step and P[] was migrated. */
void ml_deep_orbit_after_domain_decomp(void);

/* Snapshot hooks around write_file() in io.cc: evaluate exact sub-integrated (x, v)
 * at All.Ti_Current without mutating the live chord trajectory. */
void ml_deep_orbit_snapshot_begin(void);
void ml_deep_orbit_snapshot_end(void);

/* Preflight memory accounting and one-time startup pool allocation for op1_flow device buffers. */
void ml_deep_orbit_preflight_bytes(long long *device_bytes, long long *pinned_host_bytes);
bool ml_deep_orbit_alloc_op1_pools(void);

/* Called at end of run in main.cc to print telemetry (and release device pools). */
void ml_deep_orbit_release_device_pools(void);
void ml_deep_orbit_finalize(void);

#endif /* GRAVITY_DEEP_ORBIT */

#endif /* GIZMO_GRAVITY_DEEP_ORBIT_H */
