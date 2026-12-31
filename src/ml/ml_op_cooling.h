/* ============================================================================
 * GIZMO-ML General On-The-Fly Thermochemistry / Cooling Operator
 * (`src/ml/ml_op_cooling.{h,cc}`)
 *
 * Purely local, geometry- and IC-agnostic thermochemistry surrogate built on
 * Engine 1 (`ml_engine.{h,cc}`), with 0 bytes added to particle_data/gas_cell_data:
 *
 *   Inputs  (6D, strictly local thermodynamic state — ZERO spatial/disk inputs):
 *     x[0] = log(rho_phys / ref_rho)
 *     x[1] = xi(u0, u_min) = ln((max(u0, u_min) - u_min + eps*u_min) / u_min)
 *     x[2] = log((Z_tot + 1e-4) / 0.02)     (0.0 when !METALS)
 *     x[3] = log((dt_phys + 1e-12) / ref_dt)
 *     x[4] = ne0                            (initial electron fraction per H)
 *     x[5] = asinh(du_hydro / max(u0, u_min)) (unsplit hydro work over dt, or 0)
 *
 *   Outputs (2D, radiative-residual parameterization):
 *     y[0] = dxi = xi(u1, u_min) - xi(max(u_min, u0 + du_hydro), u_min)
 *     y[1] = ne1
 *
 * Two composable modes via ONE single source of truth:
 *   1. Standalone Mode (`MLCoolingOpMode = 1` in params.txt, default 0 = Native):
 *      Called directly inside `cooling_parent_routine()` on ANY GIZMO simulation
 *      (turbulent box, collapsing cloud, galaxy disk, cosmological zoom-in).
 *      Runs GPU-native Kokkos inference on active cells with automatic per-cell
 *      OOD fallback to exact native `DoCooling()` and online drift retraining.
 *   2. Composable Super-Step Mode:
 *      Called by any multi-level super-stepper (`ml_superstep.cc`, etc.) for
 *      multiplicative Strang-split PdV + radiative cooling with exact substep
 *      radiated energy accounting `sum(u_cooled - u_half)`.
 * ============================================================================ */

#ifndef GIZMO_ML_OP_COOLING_H
#define GIZMO_ML_OP_COOLING_H

#include <stdint.h>
#include <stddef.h>
#include <mpi.h>

#ifdef ML_NEURAL_POTENTIAL

#ifdef COOLING
#include "../cooling/cooling.h"
#endif

extern int g_ml_cooling_op_mode_param; /* 0 = off (Native, default), 1 = standalone Engine 1 GPU/CPU cooling */

void ml_op_cooling_set_mode(int mode);
int  ml_op_cooling_get_mode(void);
bool ml_op_cooling_init(void);
void ml_op_cooling_reset_published(void);
void ml_op_cooling_set_native_only_override(bool force_native);
void ml_op_cooling_finalize(void);

/* Standalone thermochemistry admission (Law 1 Zero-Refusal: ONLY off if master switch is off
 * OR literally NO thermochemistry — neither COOLING nor RT_CHEM_PHOTOION — is compiled). */
bool ml_op_cooling_standalone_compile_supported(void);
bool ml_op_cooling_standalone_enabled(void);

/* Unified schema-backed full-output GPU cooling operator (H = next_pow2(max(D_in, D_out, 64)))
 * and CHIMES pre/post conservation-projection rejection unit test. */
bool ml_op_cooling_register_schema_full_output(int n_aux_all, MPI_Comm comm);
bool ml_op_cooling_test_chimes_constraint_rejection(void);

#ifdef COOLING
/* Collective pre-step hook (MUST be called by ALL MPI ranks before any N_active == 0 early return):
 * checks previous step's global OOD rate and performs collective Engine 1 training/retraining if needed. */
void ml_op_cooling_prepare_standalone_step(const int *d_map, const int *h_indices, int n_active);

/* Rank-local GPU in-place path (ZERO MPI calls): evaluates ML cooling on d_map[0..n_active-1],
 * compacts ONLY OOD cells back into d_map[0..*n_ood_out-1]. */
bool ml_op_cooling_apply_standalone_device(int *d_map, int n_active, int *n_ood_out);

/* Rank-local Host path (ZERO MPI calls): evaluates ML cooling on host active list,
 * compacts ONLY OOD cells in-place. */
bool ml_op_cooling_apply_standalone_host(int *h_indices, int n_active, int *n_ood_out);

/* Budgeted live (state1 -> state2) capture around native cooling_parent_routine() for
 * flag-/module-agnostic training (CHIMES, Grackle, SGChem, coupled RT/CR/dust/two-temp, etc.). */
bool ml_op_cooling_wants_live_capture(void);
bool ml_op_cooling_live_capture_begin(const int *d_map, const int *h_indices, int n_active);
void ml_op_cooling_live_capture_end(void);

/* Non-blocking Engine 1 DAG async slot-1 training + held-out certification for Super-Stepping
 * (zero synchronous foreground training on either standalone slot 0 or super-step slot 1!). */
bool ml_op_cooling_submit_async_on_cells(MPI_Comm comm, uint64_t topo_epoch,
                                         const int *cell_indices, int n_cells,
                                         double dt_ref, int64_t req_tok);
int  ml_op_cooling_poll_certify_async(MPI_Comm comm);
void ml_op_cooling_cancel_async(void);
bool ml_op_cooling_slot1_busy_collective(MPI_Comm comm);
bool ml_op_cooling_is_ss_published(void);

bool ml_op_cooling_eval_strang_batch(bool use_neural,
                                     const int *p_idx, int ng,
                                     const double *u0_g, const double *u_adiab_g,
                                     double dt_w, double gamma_gas,
                                     double *u1_out, double *duc_out, double *ne1_out,
                                     const double *rho0_override_opt = nullptr,
                                     const double *ne0_override_opt = nullptr);
#endif /* COOLING */

#if defined(RT_CHEM_PHOTOION) && (!defined(COOLING) || (defined(COOL_GRACKLE) && !(COOL_GRACKLE_CHEMISTRY > 0)))
#define ML_RTCHEM_STANDALONE_COMPILED 1
/* Independent photoionization chemistry owner matching run.cc's rt_update_chemistry() guard
 * (both RT_CHEM_PHOTOION && !COOLING and Grackle-tables COOL_GRACKLE && !(COOL_GRACKLE_CHEMISTRY > 0)).
 * Trains asynchronously via Engine 1 on live (state1 -> state2) photoionization transitions
 * and runs GPU-resident batched inference and bounded capture directly in device memory. */
void ml_op_rtchem_prepare_standalone_step(int n_active);
bool ml_op_rtchem_apply_standalone_device(int *d_indices, int n_active, int *n_ood_out);
bool ml_op_rtchem_apply_standalone_host(int *h_indices, int n_active, int *n_ood_out);
bool ml_op_rtchem_wants_live_capture(void);
bool ml_op_rtchem_live_capture_begin_device(const int *d_indices, int n_active);
void ml_op_rtchem_live_capture_end_device(void);
bool ml_op_rtchem_live_capture_begin(const int *h_indices, int n_active);
void ml_op_rtchem_live_capture_end(void);
#ifdef RT_IMPLICIT_SCHUR_CORE
/* Rank-local device scratch batch helpers for rt_chem_step_scratch_cells_dev() (no MPI collectives). */
bool ml_op_rtchem_apply_scratch_device(int n_cells, struct particle_data *d_P_sub,
                                       struct gas_cell_data *d_C_sub, const double *d_dt_phys,
                                       int **d_ood_idx_out, int *n_ood_out);
bool ml_op_rtchem_scratch_capture_begin_device(int n_cells, const struct particle_data *d_P_sub,
                                               const struct gas_cell_data *d_C_sub, const double *d_dt_phys);
void ml_op_rtchem_scratch_capture_end_device(const struct particle_data *d_P_sub,
                                             const struct gas_cell_data *d_C_sub, int n_cells);
#endif
#endif /* ML_RTCHEM_STANDALONE_COMPILED */

#endif /* ML_NEURAL_POTENTIAL */
#endif /* GIZMO_ML_OP_COOLING_H */
