/*
 * ml_whole_state_census.h
 *
 * Zero-mutation whole-state macro-stepper diagnostic census and compile-time
 * const timestep policy verification.
 *
 * Runtime control (params.txt, under ML_NEURAL_POTENTIAL):
 *   MLWholeStateMode = 0  (default): OFF (zero allocations, zero MPI, zero overhead)
 *   MLWholeStateMode = 1           : Zero-mutation diagnostic census
 *
 * Measures on real production runs with zero simulation mutation:
 *   1. Sampled final-state byte-exact immutability & monotonicity self-check
 *      (All, P[], CellP[]) plus uncapped +inf positive control
 *   2. Exact step-boundary ex-IO wallclock split (subtracting CPU_SNAPSHOT;
 *      Flag_FullStep == 1 vs sub-bin steps, per HighestActiveTimeBin)
 *   3. Synchronized full-box macro-window admission f_wall(K) for K = 2, 4, 8, 16, 32
 *      (total window ex-IO coverage, endpoint full-step coverage, rejection reasons)
 *   4. Post-assignment uncapped (+inf) & capped dominant timestep limiter breakdown
 *      via compile-time const TimestepReadOnlyDiagPolicy (ALL / Gas / DM+Stars / Sinks)
 *   5. Fail-closed node-local incremental RAM gate (DeltaRAM_node vs /proc/meminfo MemAvailable)
 *   6. Periodic full-step progress & collective summaries so wall-killed runs keep data
 */
#ifndef GIZMO_ML_WHOLE_STATE_CENSUS_H
#define GIZMO_ML_WHOLE_STATE_CENSUS_H

#ifdef ML_NEURAL_POTENTIAL

extern int g_ml_whole_state_mode_param; /* 0 = off (default), 1 = zero-mutation diagnostic census */

void ml_whole_state_set_mode(int mode);
int  ml_whole_state_get_mode(void);
void ml_whole_state_census_after_drift(void);
void ml_whole_state_census_record_step(double dt_disp, int pm_synced_at_t0);
void ml_whole_state_census_finalize(void);

#endif /* ML_NEURAL_POTENTIAL */

#endif /* GIZMO_ML_WHOLE_STATE_CENSUS_H */
