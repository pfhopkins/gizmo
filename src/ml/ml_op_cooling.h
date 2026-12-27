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
void ml_op_cooling_finalize(void);

#ifdef COOLING
/* Standalone cooling_parent_routine() integration (0 overhead when MLCoolingOpMode == 0). */
bool ml_op_cooling_standalone_compile_supported(void);
bool ml_op_cooling_standalone_enabled(void);

/* Collective pre-step hook (MUST be called by ALL MPI ranks before any N_active == 0 early return):
 * checks previous step's global OOD rate and performs collective Engine 1 training/retraining if needed. */
void ml_op_cooling_prepare_standalone_step(const int *d_map, const int *h_indices, int n_active);

/* Rank-local GPU in-place path (ZERO MPI calls): evaluates ML cooling on d_map[0..n_active-1],
 * compacts ONLY OOD cells back into d_map[0..*n_ood_out-1]. */
bool ml_op_cooling_apply_standalone_device(int *d_map, int n_active, int *n_ood_out);

/* Rank-local Host path (ZERO MPI calls): evaluates ML cooling on host active list,
 * compacts ONLY OOD cells in-place. */
bool ml_op_cooling_apply_standalone_host(int *h_indices, int n_active, int *n_ood_out);

/* Composable Super-Step API: train purely-local cooling operator on a caller-supplied cell list
 * and evaluate multiplicative Strang-split PdV + cooling with exact substep radiated energy. */
bool ml_op_cooling_train_on_cells(MPI_Comm comm, uint64_t topo_epoch,
                                  void *fg_exec_opaque,
                                  const int *cell_indices, int n_cells,
                                  double dt_ref);

/* Non-blocking Engine 1 DAG async slot-1 training + held-out certification for Super-Stepping
 * (zero synchronous foreground training!). */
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

#endif /* ML_NEURAL_POTENTIAL */
#endif /* GIZMO_ML_OP_COOLING_H */
