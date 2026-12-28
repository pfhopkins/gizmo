/* ============================================================================
 * Standalone Classical GPU-Resident Implicit Multi-Group M1 Schur-PCG Solver
 * & Coupled RT-Thermochemistry (`src/radiation/rt_implicit_schur.{h,cc}`)
 *
 * Strictly classical physics and numerics (zero ML dependency, zero bytes
 * added to particle_data / gas_cell_data), compiled as a GPU_OBJ on CUDA, HIP,
 * or OpenMP-CPU via Kokkos::DefaultExecutionSpace.
 *
 * Reuses GIZMO's native device physics kernels as single source of truth:
 *   - compute_finitevol_faces()                 (MFM Face_Area_Vec)
 *   - gradient_slope_limiter_settings_for_vals() + gradient_transport_finalize_rt_impl()
 *   - rt_diffusion_explicit_compute_pair_impl() (explicit M1/FLD pair flux)
 *   - rt_source_injection_pair_body()           (source injection)
 *   - rt_apply_radpressure_work_cell()          (RP + PdV work)
 *   - rt_update_driftkick[_and_ir_kappa]_ebar() (absorption, IR, T_dust, e_bar)
 *   - rt_eddington_update_calculation()         (M1 Eddington tensor)
 *   - timestep_radiation_courant()              (M1 CFL levels)
 *   - rt_chem_step_scratch_cells_dev()          (photoionization chemistry)
 *   - rt_cooling_step_scratch_cells_dev()       (do_the_cooling_for_particle_dt)
 *
 * Supports:
 *   - RT_IMPLICIT_MODE_EXPLICIT_FCT (2): Conservative multi-level explicit
 *     flux-register M1 sub-stepper on the compact CSR graph.
 *   - RT_IMPLICIT_MODE_SCHUR_PCG    (3): Persistent multi-band TeamPolicy
 *     SPD M-matrix Schur-complement Jacobi-PCG + monotone donor-scaled
 *     antisymmetric flux commit + symmetric 2nd-order Strang-split coupled
 *     RT-thermo with exact time-averaged e_bar.
 *   - Standalone compact-active-set TRANSPORT_SUBCYCLE accelerator
 *     (rt_implicit_try_transport_subcycle_step, enabled via RT_IMPLICIT_SCHUR).
 * ============================================================================ */

#ifndef GIZMO_RT_IMPLICIT_SCHUR_H
#define GIZMO_RT_IMPLICIT_SCHUR_H

#include <stdint.h>
#include <stddef.h>
#include <mpi.h>
#include <vector>

#if defined(RT_IMPLICIT_SCHUR_CORE) && defined(RADTRANSFER)

enum RtImplicitSolverMode {
    RT_IMPLICIT_MODE_EXPLICIT_FCT = 2,
    RT_IMPLICIT_MODE_SCHUR_PCG    = 3
};

/* Per-rank output payload returned by rt_implicit_solve_region_collective() and
 * applied strictly MPI-free on commit. Dynamically sized to N_RT_FREQ_BINS. */
struct RtImplicitRegionResult {
    bool                valid               = false;
    bool                used_warm_start     = false;
    int                 n_local_gas         = 0;
    int                 n_bands             = 0;
    int                 substeps_taken      = 0;
    int                 pcg_iters           = 0;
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
    std::vector<double> mu_new;       /* [g] MeanMolecularWeight from scratch cooling (COOLING) */
    std::vector<double> temp_new;     /* [g] Temperature from scratch cooling (COOLING) */
    std::vector<double> gamma_new;    /* [g] Gamma from scratch cooling (COOLING) */
#ifdef EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS
    std::vector<double> u_anchor_new; /* [g] u_anchor from scratch cooling (EOS_ANCHOR_INTERNALENERGY_IN_DRIFTS) */
#endif
#if defined(EOS_GENERAL) && defined(EOS_CARRIES_YE)
    std::vector<double> ye_new;       /* [g] electron fraction Ye (NUCLEAR_NETWORK_NEUTRINOS / EOS_CARRIES_YE) */
#endif
    std::vector<double> ne_new;       /* [g] */
    std::vector<double> hi_new;       /* [g] */
    std::vector<double> hii_new;      /* [g] */
#ifdef RT_CHEM_PHOTOION_HE
    std::vector<double> hei_new;      /* [g] */
    std::vector<double> heii_new;     /* [g] */
    std::vector<double> heiii_new;    /* [g] */
#endif
    std::vector<double> dv_rad;       /* [g * 3 + d] radiation-pressure & emission/absorption Vel increment */
    std::vector<double> dv_pred_cool; /* [g * 3 + d] cooling-only VelPred recoil increment */

    /* Conservative two-way 1-ring exterior ghost return (unique local owned exterior gas indices) */
    std::vector<int>    ext_ghost_idx;
    std::vector<double> ext_ghost_dE;      /* [k * n_bands + b] */
#ifdef RT_INFRARED
    std::vector<double> ext_ghost_ir_tw;   /* [k] signed T-weighted IR exchange (dE_IR / T_donor) */
    std::vector<double> ext_ghost_ir_tmax; /* [k] max incoming core donor Radiation_Temperature */
#endif
};

/* Device pointer view into the assembled multi-band Schur-PCG linear system,
 * exposed strictly to optional external warm-start hooks (unused in classical calls). */
struct RtImplicitDevView {
    const struct particle_data *d_P_sub     = nullptr;
    const struct gas_cell_data *d_C_sub     = nullptr;
    const int                  *d_row_ptr   = nullptr;
    const int                  *d_col_idx   = nullptr;
    const double               *d_V         = nullptr;
    const double               *d_u_n       = nullptr;
    const double               *d_u_jac     = nullptr;
    const double               *d_u_cur     = nullptr;
    const double               *d_edge_G    = nullptr;
    const double               *d_diag      = nullptr;
    const double               *d_rhs       = nullptr;
    const double               *d_g_sum_dt  = nullptr;
    const double               *d_cell_lu   = nullptr;
    const double               *d_src_rates = nullptr;
    double                     *d_warm_u    = nullptr; /* writable [NB * n_core] warm initial guess */
    size_t                      nnz         = 0u;
    int                         n_bands     = 0;
    int                         seg_idx     = 0;
    int                         k_macro_idx = 0;
    int                         k_macro_tot = 0;
};

/* Optional external warm-start callback interface (nullptr in all classical calls). */
struct RtImplicitWarmStartHooks {
    void *ctx = nullptr;
    void (*prepare_window)(void *ctx, MPI_Comm comm, double lum_tot_now,
                           bool *want_warm_out, bool *collect_sample_out, bool *need_xval_out) = nullptr;
    bool (*predict_warm_dev)(void *ctx, const RtImplicitDevView *dv,
                             int n_core, int n_tot, double dt_macro) = nullptr;
    void (*after_solve_dev)(void *ctx, const RtImplicitDevView *dv,
                            int n_core, int n_tot, double dt_macro,
                            bool do_xval, bool do_sample, MPI_Comm comm,
                            bool *keep_warm_out) = nullptr;
    void (*on_segment_guard)(void *ctx, MPI_Comm comm, int seg_idx, bool guard_ok) = nullptr;
    void (*on_guard_fallback)(void *ctx, bool was_warm) = nullptr;
    void (*finish_window)(void *ctx, MPI_Comm comm, uint64_t topo_epoch, double lum_tot_now) = nullptr;
};

/* Release persistent device workspace and print summary if calls > 0. */
void rt_implicit_schur_finalize(void);

/* Query classical solver telemetry counters. */
void rt_implicit_schur_get_stats(uint64_t *calls, uint64_t *substeps, uint64_t *pcg_iters,
                                 uint64_t *cap_vetoes, uint64_t *guard_fallbacks,
                                 uint64_t *fct_hits, double *eval_ms);

/* Collective compact-region multi-group M1 RT + coupled thermochemistry solve.
 * Strictly collective on `comm`; returns false (with res_out.valid == false) on any
 * cap, straddling source, displacement, cut-consistency, or solver refusal.
 * When `allow_nonfatal_probe == false`, cooling errors use native fail-closed endrun(). */
bool rt_implicit_solve_region_collective(MPI_Comm comm, uint64_t topo_epoch,
                                         int mode, bool is_modeb,
                                         bool allow_explicit_fallback,
                                         bool allow_nonfatal_probe,
                                         double dt_w,
                                         const double x_cut[3], double r_cut,
                                         const int *core_gas_idx, int n_core_gas_loc,
                                         const double *core_pos_end,
                                         const double *core_vel_end,
                                         const double *core_u_hydro_end,
                                         const int *core_src_idx, int n_core_src_loc,
                                         RtImplicitRegionResult &res_out,
                                         const RtImplicitWarmStartHooks *warm_hooks = nullptr,
                                         int k_macro_override = 0,
                                         bool apply_rad_pressure = true);

/* Pre-kick feasibility check for cross-cut radiation energy credits. */
bool rt_implicit_check_crosscut_feasible(int n_bands,
                                         const double *rad_e_cross_band_glob,
                                         double m_gas_committed_glob,
                                         const double *e_rad_committed_glob);

/* Strictly MPI-free commit helper applying evolved interior RT state (when rt_res != nullptr)
 * plus optional conservative cross-cut per-band photon credits, clearing stale rates, and
 * refreshing predicted fields & Eddington tensors. */
bool rt_implicit_apply_region_commit(const int *p_idx, int ng,
                                     const RtImplicitRegionResult *rt_res,
                                     const double *rad_e_cross_band_glob,
                                     double m_gas_committed_glob,
                                     const double *e_rad_committed_glob);

/* Standalone classical compact-active-set implicit RT subcycle step (active under RT_IMPLICIT_SCHUR).
 * Returns true if the step was solved and committed on all ranks (setting *did_cooling_out = true
 * when coupled cooling was performed so the caller does not double-cool), or false to fall through
 * unchanged to the native explicit TRANSPORT_SUBCYCLE loop. */
bool rt_implicit_try_transport_subcycle_step(bool *did_cooling_out,
                                             bool (*skip_cell_fn)(int) = nullptr);

#ifdef RT_IMPLICIT_SCHUR_SELF_TEST
bool rt_implicit_schur_self_test_all(MPI_Comm comm);
#endif

#endif /* RT_IMPLICIT_SCHUR_CORE && RADTRANSFER */

#endif /* GIZMO_RT_IMPLICIT_SCHUR_H */
