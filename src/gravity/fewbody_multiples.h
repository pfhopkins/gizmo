#ifndef GIZMO_GRAVITY_FEWBODY_MULTIPLES_H
#define GIZMO_GRAVITY_FEWBODY_MULTIPLES_H

#ifdef GRAVITY_FEWBODY_MULTIPLES

/* Called at the start of find_timesteps() before individual particle bins are assigned. */
void ml_fewbody_prepare_step(double dt_displacement);

/* Called inside find_timesteps() serial assignment loop for each active particle i
 * with its freshly computed native bin. Returns promoted bin (>0) or 0 if unchanged. */
int  ml_fewbody_maybe_promote_bin(int i, int native_bin);

/* True for members opening a few-body window on this step (skips mode-0 half-kick). */
bool ml_fewbody_is_opening_member(int i);

/* True for members closing a few-body window on this step (skips mode-1 half-kick & Hermite pass 2). */
bool ml_fewbody_is_closing_member(int i);

/* True when any few-body member suppresses its gravity kick for this kick mode (0=open, 1=close). */
bool ml_fewbody_has_kick_suppression(int mode);

/* True when a member is in-flight OR closing (excludes whole multiple from native Hermite predictor/corrector). */
bool ml_fewbody_is_hermite_excluded(int i);

/* Full particle identity tuple for device-readable Hermite exclusion (matches FBKey). */
struct FewbodyExcludedKey
{
    MyIDType     id;
    MyIDType     child;
    unsigned int gen;
};

/* Device-readable sorted list of Hermite-excluded Type-5 full identity tuples. */
void ml_fewbody_get_excluded_keys_device(const FewbodyExcludedKey **keys_out, int *n_out);

/* True if any few-body window is currently in flight (defers periodic restarts & guards wakeups). */
bool ml_fewbody_is_window_open(void);

/* True if particle i is currently an in-flight few-body member (guards AGS wakeups). */
bool ml_fewbody_is_inflight_member(int i);

/* Called right after do_first_halfstep_kick() in run.cc (AFTER HermiteOnlyFlag=1 gravity_tree!):
 * gathers fresh (Pos, Vel, GravAccel, GravJerk), integrates each N=2..16 multiple once on rank 0
 * with adaptive 4th-order Hermite + per-member (a_ext, j_ext), and sets chord velocity + P[i].dp. */
void ml_fewbody_open_windows(void);

/* Called right after drift in run.cc (before domain_Decomposition): restores exact (x_end, v_end),
 * updates P[i].dp, and arms closing-step suppression for mode-1 kick & Hermite pass 2. */
void ml_fewbody_close_due_windows(void);

/* Called right before do_hermite_prediction() in run.cc to revalidate particle indices if
 * calculate_non_standard_physics() (e.g. SINK_WIND_SPAWN / merge_split) rearranged P[],
 * and to force-close any window whose member mass mutated mid-window. */
void ml_fewbody_before_hermite_step(void);

/* Translate cached window coordinates on periodic box-randomization frame shifts (domain.cc). */
void ml_fewbody_apply_frame_shift(const double delta[3]);

/* Force-close any open window at All.Ti_Current (used before final-time restart or mid-window mutation). */
void ml_fewbody_force_close_now(void);

/* Called on every tree step in run.cc to clear unconsumed carried P[i].dp on tree rebuilds. */
void ml_fewbody_on_tree_step(int tree_rebuilt);

/* Called AFTER gizmo_full_drift_to(All.Ti_Current) and BEFORE domain_Decomposition() in run.cc:
 * cleanly evaluates exact (x, v) at All.Ti_Current and closes any open window before P[] migrates. */
void ml_fewbody_before_domain_decomp(void);

/* Called right after domain_Decomposition() in run.cc: synchronizes closing-member keys across ranks. */
void ml_fewbody_after_domain_decomp(void);

/* Snapshot hooks around write_file() in io.cc: write exact physical (x(t), v(t)) into P[]
 * (which IO_HERMITE_SYNC reads directly since members are Hermite-excluded while in-flight). */
void ml_fewbody_snapshot_begin(void);
void ml_fewbody_snapshot_end(void);

/* Non-collective device-pool release (called before gizmo_kokkos_finalize() on controlled stop and finalize). */
void ml_fewbody_release_device_pools(void);

/* Called at end of run in main.cc to print telemetry. */
void ml_fewbody_finalize(void);

#endif /* GRAVITY_FEWBODY_MULTIPLES */

#endif /* GIZMO_GRAVITY_FEWBODY_MULTIPLES_H */
