#ifndef GIZMO_ML_WHOLE_STATE_STEP_H
#define GIZMO_ML_WHOLE_STATE_STEP_H

/* ============================================================================
 * Whole-State Macro-Stepper (Synchronized Full-Box K in {1, 2, 4, 8})
 *
 * Modes (runtime parameter MLWholeStateMode):
 *   0 = OFF (default; zero additional P/CellP storage)
 *   1 = Zero-mutation diagnostic census (ml_whole_state_census.{h,cc})
 *   2 = Neural whole-state macro-stepper (Engine 1 idle-GPU SO(3)-equivariant
 *       training via ml_engine_schema_dag + single rollback checkpoint + audit)
 *   3 = Classical Kx macro-step control (zero residual, identical pipeline for
 *       accuracy-matched classical reference comparison)
 * ============================================================================ */

#ifdef ML_NEURAL_POTENTIAL

#include "../declarations/allvars.h"
#include "ml_whole_state_census.h"

/* Register schema-backed Engine 1 operator before ml_engine_init_runtime(). */
void ml_whole_state_step_register(void);

/* Finalize, release device/host buffers, and print globally reduced rank-0 summary. */
void ml_whole_state_step_finalize(void);

/* Bump local/global discrete-event epoch when actual topology/discrete events occur (> 0). */
void ml_whole_state_note_global_discrete_events(long long event_count);

/* O(n_moved) rearrange_particle_sequence() & split/merge lifecycle hooks:
 * keep all slot-indexed sidecars (promoted_mask, y_res, L1 active/reverse maps) aligned
 * across routine unpromoted spawns/compactions while forcing collective rollback whenever
 * any promoted (WS_OWN_ACTIVE) particle is mutated, converted, or eliminated. */
void ml_whole_state_note_slot_mutated(int idx);
void ml_whole_state_note_numpart_grown(int new_numpart);
void ml_whole_state_note_rearrange_begin(int orig_numpart, int new_numpart, bool has_conversions);
void ml_whole_state_note_rearrange_swap(int a, int b);
void ml_whole_state_note_rearrange_elim_slot(int idx);
void ml_whole_state_note_rearrange_move(int dst, int src);
void ml_whole_state_note_rearrange_end(int final_numpart, bool overflow_or_err);

/* Active macro-step query hooks used by timestep.cc and run.cc. */
bool        ml_whole_state_is_macro_active(void);
bool        ml_whole_state_is_l1_active(void);
bool        ml_whole_state_has_modeb_staged(void);
void        ml_whole_state_on_controlled_stop(void);
bool        ml_whole_state_window_open(void);
void        ml_whole_state_before_restart_write(void);
bool        ml_whole_state_is_assigning_t0(void);
bool        ml_whole_state_is_macro_endpoint(void);
bool        ml_whole_state_is_l1_endpoint(void);
bool        ml_whole_state_needs_tree_rebuild(void);
bool        ml_whole_state_has_abort_pending(void);
bool        ml_whole_state_requires_native_all_ops(void);
bool        ml_whole_state_all_promoted(void);
bool        ml_whole_state_particle_is_promoted(int i);
bool        ml_whole_state_skip_hermite_particle(int i);
bool        ml_whole_state_skip_hermite_pass(void);
int         ml_whole_state_active_bin(void);
integertime ml_whole_state_active_dt_step(void);
/* Returns true if macro-step overrides PM ti_step at t_0 (K>=2); false preserves native PM clock. */
bool        ml_whole_state_override_pm_step(integertime *out_ti_step_pm);
/* Post-opening-kick snapshot & interior PM-kick tracker (preserves mid-window external
 * writes from feedback/sinks/fluxes without erasing them in Item-1). */
void        ml_whole_state_after_hermite_opening_pass(void);
void        ml_whole_state_after_opening_kick(void);
void        ml_whole_state_on_interior_pm_kick(double dt_gravkick);
#ifdef BOX_SHEARING
/* Record exact pre-Coriolis short-range GravAccel right before shearing_sheet_coriolis_boris(). */
void        ml_whole_state_record_pre_coriolis_grav(void);
#endif

/* Pre-find_timesteps entry (after storage adaptive step and find_dt_displacement_constraint()):
 * runs portable GPU read-only native bin pass, admission, pre-move GPU SO(3) inference,
 * collective pre-endpoint OOD vote, and single host rollback checkpoint save. */
void ml_whole_state_before_find_timesteps(double dt_disp);

/* Post-find_timesteps hook on unmodified native 1x steps: verifies read-only bin parity
 * (fail-closed on mismatch) and opens aligned capture windows for K in {1, 2, 4, 8}. */
void ml_whole_state_after_find_timesteps_native(double dt_disp);

/* Post-drift Item-1 hook (after find_next_sync_point_and_drift()): verifies unchanged topology,
 * applies conserved + ml_state::predicted_partner residuals, forces exact endpoint tree walk
 * under ADAPTIVE_TREEFORCE_UPDATE, checks PM_PLACEHIGHRESREGION bounds, and runs position
 * bookkeeping. Returns false if rolled back to t_0. */
bool ml_whole_state_after_drift_apply_item1(void);

/* Pre-closing-kick symplectic hook for standalone L1 Neural Potential commits: adjusts
 * P[i].Vel/dp by -(dtk_m - dtk_sub_i)*(a_nat - a_theta) immediately before do_second_halfstep_kick()
 * so the closing kick produces v_roll + dtk_sub_i*(a_nat - a_theta) prior to boundary handling. */
bool ml_whole_state_has_pending_symp_close(void);
void ml_whole_state_before_closing_kick(void);

/* Post-Hermite step-end hook (after do_hermite_correction()):
 * - On active macro-step: checks transactional discrete-event invariance, conservation,
 *   canonical momentum projection, and scheduled audit comparison (commits or rolls back).
 * - On native 1x step: resolves pending audit comparisons and harvests due capture windows
 *   via identity-only global uniqueness + MPI_Alltoallv + forward-replay preimage into Engine 1. */
bool ml_whole_state_step_end(void);

#endif /* ML_NEURAL_POTENTIAL */
#endif /* GIZMO_ML_WHOLE_STATE_STEP_H */
