/* ============================================================================
 * GIZMO-ML Stage 4B-PM: Schema-Complete Audited Long-Range PM Predictor
 * (`src/ml/ml_pm_predictor.h`)
 *
 * Audited long-range PM predictor for GIZMO (`#ifdef PMGRID`):
 *   - Hooked at src/gravity/longrange.cc:129 (covers periodic, non-periodic,
 *     PM_PLACEHIGHRESREGION, EVALPOTENTIAL, COMPUTE_TIDAL_TENSOR_IN_GRAVTREE)
 *   - Exact cumulative unwrapped displacement PM_Disp_Anchor[3] via Motion adapter
 *   - Restrictive per-particle native smoothing scale All.Asmth[0]/min(Asmth[0..1])
 *   - Full-window interior shadow certification (k = 1..K_pm) bound to
 *     (model_gen, norm_hash, schema_id, K_pm, mesh_geom_sig)
 *   - FREE 100% window-end audit on every re-anchor tick + collective step-down
 *   - Dual RMS + per-particle weak-field relative tail (<= 0.05) gates
 *   - 5 unconfounded modes: 0=Native, 1=Reuse-Old-PM, 2=Linear PM-Jerk,
 *     3=Neural 4B-PM (Engine 1 idle GPU), 4=Idle Overhead Probe
 * ============================================================================ */

#ifndef GIZMO_ML_PM_PREDICTOR_H
#define GIZMO_ML_PM_PREDICTOR_H

#ifdef ML_NEURAL_POTENTIAL

extern int g_ml_pm_mode_param; /* 0=Native (default), 1=Reuse, 2=LinearJerk, 3=Neural4BPM, 4=IdleProbe */

void ml_pm_set_mode(int mode);
int  ml_pm_get_mode(void);
bool ml_pm_init(void);
void ml_pm_reset_anchors_after_init(void);
void ml_pm_set_native_only_override(bool force_native);
void ml_pm_note_split_inherited(long long count);
void ml_pm_finalize(void);

#ifdef PMGRID
/* Called at src/gravity/longrange.cc right after SELFGRAVITY_OFF check.
 * Returns true iff ALL ranks collectively approved skipping native PM solvers
 * (and predicted mesh fields have already been written to P[]). */
bool ml_pm_before_native(void);

/* Called at src/gravity/longrange.cc right after native PM solvers complete
 * and BEFORE the analytic non-periodic background term (longrange.cc:217). */
void ml_pm_after_native(void);

/* Called at src/core/accel.cc right after gravity_tree() completes so tidal
 * tensor audits read 100% fresh, synchronized P[i].tidal_tensorps for active particles. */
void ml_pm_after_gravtree(void);
#endif

#endif /* ML_NEURAL_POTENTIAL */

#endif /* GIZMO_ML_PM_PREDICTOR_H */
