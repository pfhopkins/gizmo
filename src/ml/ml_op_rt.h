/* ============================================================================
 * GIZMO-ML General Multi-Group M1 Radiative Transfer & Coupled RT-Thermo
 * Operator (`src/ml/ml_op_rt.{h,cc}`)
 *
 * Strictly geometry- and IC-agnostic, 0 bytes added to P[]/CellP[], compiled
 * as GPU_OBJ (CUDA / HIP / OpenMP). Executes compact-graph M1 transport on
 * portable multi-threaded host Kokkos (`Kokkos::DefaultHostExecutionSpace`)
 * alongside GPU-resident `ml_superstep` / Engine 1 training, reusing GIZMO's
 * native KOKKOS_INLINE_FUNCTION kernels as single source of truth:
 *   - compute_finitevol_faces()                 (MFM Face_Area_Vec)
 *   - rt_diffusion_explicit_compute_pair_impl() (M1/FLD pair flux)
 *   - rt_source_injection_pair_body()           (source injection)
 *   - rt_apply_radpressure_work_cell()          (RP + PdV work)
 *   - rt_update_driftkick[_and_ir_kappa]()      (absorption, IR, T_dust)
 *   - rt_eddington_update_calculation()         (M1 Eddington tensor)
 *   - timestep_radiation_courant()              (M1 CFL levels)
 *   - ml_rt_chem_step_scratch_cells()           (photoionization chemistry)
 *   - ml_cooling_step_scratch_cells()           (do_the_cooling_for_particle)
 *
 * Supports three solver arms on the same compact CSR neighbor graph:
 *   - mode=2: Conservative per-cell-level compact-graph M1 sub-stepper
 *   - mode=3: Cold-start Schur-complement Picard-PCG + flux-form commit
 *   - mode=1: Engine 1 neural warm-start + Schur-complement Picard-PCG
 *             defect-correction + antisymmetric flux-form commit +
 *             native rt_update_driftkick + collective accuracy guard
 * ============================================================================ */

#ifndef GIZMO_ML_OP_RT_H
#define GIZMO_ML_OP_RT_H

#include <stdint.h>
#include <stddef.h>
#include <mpi.h>
#include <vector>

#if defined(ML_NEURAL_POTENTIAL) && defined(RADTRANSFER)

/* Per-rank output payload returned by ml_op_rt_solve_window_collective() before
 * Engine 2 projection and applied strictly MPI-free on commit. Dynamically sized
 * to N_RT_FREQ_BINS (zero hardcoded 16-band limit). */
struct MlRtWindowResult {
    bool                valid               = false;
    bool                used_neural         = false;
    int                 n_local_gas         = 0;
    int                 n_bands             = 0;
    int                 substeps_taken      = 0;
    int                 picard_iters        = 0;
    double              max_rel_res         = 0.0;
    double              max_floor_frac      = 0.0;
    double              boundary_rel_change = 0.0;

    /* Per-local-gas evolved states (indexed by g = 0..n_local_gas-1 matching core_gas_idx[g]) */
    std::vector<double> rad_e;        /* [g * n_bands + b] */
    std::vector<double> rad_flux;     /* [(g * n_bands + b) * 3 + d] */
    std::vector<double> rad_kappa;    /* [g * n_bands + b] */
    std::vector<double> t_dust;       /* [g] */
    std::vector<double> t_rad;        /* [g] */
    std::vector<double> ir_pending;   /* [g] InternalEnergy_FromIR_Pending (RT_INFRARED) */
    std::vector<double> sink_e_pend;  /* [g] Injected_Sink_Energy (SINK_THERMALFEEDBACK) */
    std::vector<double> delay_hii;    /* [g] DelayTimeHII (GALSF_FB_FIRE_RT_HIIHEATING) */
    std::vector<double> f_mol;        /* [g] MolecularMassFraction (COOL_MOLECFRAC_NONEQM) */
    std::vector<double> f_mol_nh;     /* [g] MolecularMassFraction_perNeutralH (COOL_MOLECFRAC_NONEQM) */
    std::vector<double> u_new;        /* [g] */
    std::vector<double> du_rt_cool;   /* [g] net thermal delta from coupled RT + cooling */
    std::vector<double> ne_new;       /* [g] */
    std::vector<double> hi_new;       /* [g] */
    std::vector<double> hii_new;      /* [g] */
    std::vector<double> dv_rad;       /* [g * 3 + d] radiation-pressure velocity increment */

    /* Sync Mode A conservative two-way 1-ring exterior ghost return (local owned exterior indices) */
    std::vector<int>    ext_ghost_idx;
    std::vector<double> ext_ghost_dE; /* [k * n_bands + b] */
};

/* Lifecycle & Engine 1 registration (zero overhead when MLSuperstepMode == 0). */
bool ml_op_rt_init(void);
void ml_op_rt_reset_published(void);
void ml_op_rt_finalize(void);
void ml_op_rt_get_stats(uint64_t *calls, uint64_t *substeps, uint64_t *cap_vetoes,
                        uint64_t *guard_fallbacks, double *train_ms, double *eval_ms);

/* Collective pre-proposal interior multi-group M1 RT + coupled thermochemistry solve.
 * Runs BEFORE Engine 2 energy/momentum projection; strictly collective on `comm`.
 * Returns false (with res_out.valid == false) on any fail-closed cap, straddling source,
 * excessive displacement, luminosity drift, Mode B cut-consistency violation, or solver failure. */
bool ml_op_rt_solve_window_collective(MPI_Comm comm, uint64_t topo_epoch,
                                      int mode, bool is_modeb, double dt_w,
                                      const double x_cut[3], double r_cut,
                                      const int *core_gas_idx, int n_core_gas_loc,
                                      const double *core_pos_end,
                                      const double *core_vel_end,
                                      const double *core_u_hydro_end,
                                      const int *core_src_idx, int n_core_src_loc,
                                      MlRtWindowResult &res_out);

/* Pre-kick feasibility check for Mode B cross-cut radiation energy credits.
 * Returns false if any negative per-band credit exceeds available committed core energy. */
bool ml_op_rt_check_crosscut_feasible(int n_bands,
                                      const double *rad_e_cross_band_glob,
                                      double m_gas_committed_glob,
                                      const double *e_rad_committed_glob);

/* Strictly MPI-free commit helper applying evolved interior RT state (when rt_res != nullptr)
 * plus conservative cross-cut per-band photon credits, clearing stale rates, and refreshing
 * predicted fields & Eddington tensors. */
bool ml_op_rt_apply_window_commit(const int *p_idx, int ng,
                                  const MlRtWindowResult *rt_res,
                                  const double *rad_e_cross_band_glob,
                                  double m_gas_committed_glob,
                                  const double *e_rad_committed_glob);

/* Backward-compatible wrapper applying cross-cut credits + Eddington refresh only. */
bool ml_op_rt_eval_superstep_batch(const int *p_idx, int ng,
                                   const double *rad_e_cross_band_glob,
                                   double m_gas_committed_glob,
                                   const double *e_rad_committed_glob);

#ifdef ML_ENGINE_ENABLE_SELF_TESTS
bool ml_op_rt_self_test_all(MPI_Comm comm);
#endif

#endif /* ML_NEURAL_POTENTIAL && RADTRANSFER */

#endif /* GIZMO_ML_OP_RT_H */
