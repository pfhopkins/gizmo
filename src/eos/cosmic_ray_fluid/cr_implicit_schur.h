/* ============================================================================
 * Standalone Classical GPU-Resident Implicit Full-Spectrum Cosmic-Ray
 * Mimetic D^T W D Schur-PCG Solver (`src/eos/cosmic_ray_fluid/cr_implicit_schur.{h,cc}`)
 *
 * Strictly classical physics and numerics (ZERO ML dependency, ZERO bytes
 * added to particle_data / gas_cell_data), compiled as a GPU_OBJ on CUDA, HIP,
 * or OpenMP-CPU via Kokkos::DefaultExecutionSpace.
 *
 * Supports both single-bin COSMIC_RAY_FLUID (N_CR_PARTICLE_BINS == 1) and
 * full-spectrum CRFLUID_EVOLVE_SPECTRUM (e.g., N_CR_PARTICLE_BINS == 19):
 *   1. True symmetric Strang half-steps (dt_w / 2 forward before transport,
 *      reverse after transport) calling GIZMO's native CR_cooling_and_losses
 *      and CalculateAndAssign_CosmicRay_DiffusionAndStreamingCoefficients on
 *      local cell copies (exact Coulomb, hadronic, synchrotron, IC,
 *      Bremsstrahlung, secondary production, momentum-space bin shifts,
 *      adiabatic compression/expansion, and streaming losses + gas heating);
 *   2. Persistent single-kernel Team-per-Bin GPU Mimetic D^T W D purely
 *      field-aligned (k_perp = 0) implicit PCG (1e-7 scale-invariant tol,
 *      zero per-iteration kernel launches or host syncs, independent per-bin
 *      early exit) with two-moment M1 Backward-Euler Schur-complement
 *      diffusivity and fused Team-per-Bin Jacobi coupled E+N donor positivity
 *      limiter + field-aligned M1 flux reconstruction clipped to c_red * E;
 *   3. Fail-closed dynamical CR-pressure & velocity-impulse safeguard,
 *      CRShock & Sink_CR discrete-event fences, comoving physical-to-code
 *      scaling (kappa/a_mid^2, peculiar div_v), pre-validated zero-partial-
 *      write commit, and exact boundary-cell E+N cross-cut flux accounting;
 *   4. Optional pure-C++ CrImplicitWarmStartHooks (nullptr in all classical
 *      calls) with per-bin GPU SPD residual guard (r2_warm < r2_cold).
 * ============================================================================ */

#ifndef GIZMO_CR_IMPLICIT_SCHUR_H
#define GIZMO_CR_IMPLICIT_SCHUR_H

#include <stdint.h>
#include <stddef.h>
#include <vector>
#include <mpi.h>

#if defined(CR_IMPLICIT_SCHUR_CORE) && defined(COSMIC_RAY_FLUID)

struct CrImplicitParticleKey {
    uint64_t id       = 0ULL;
    uint64_t id_child = 0ULL;
    uint64_t id_gen   = 0ULL;
};

struct CrImplicitVec3d {
    double x = 0.0, y = 0.0, z = 0.0;
};

struct CrImplicitCellDev {
    double          vol   = 1.0;
    CrImplicitVec3d bhat{1.0, 0.0, 0.0};
    int             has_b = 0;
};

struct CrImplicitCsrEdge {
    int             j = 0;
    CrImplicitVec3d w_ij{};
    CrImplicitVec3d w_ji{};
};

/* Device pointer view into the assembled multi-bin Mimetic D^T W D linear system,
 * exposed strictly to optional external warm-start hooks (unused in classical calls). */
struct CrImplicitDevView {
    const CrImplicitCellDev *d_cells  = nullptr; /* [n_core] */
    const int               *d_roff   = nullptr; /* [n_core + 1] */
    const CrImplicitCsrEdge *d_edges  = nullptr; /* [n_edges] */
    const double            *d_kap    = nullptr; /* [n_bins * n_core] */
    const double            *d_E      = nullptr; /* [n_bins * n_core] */
    const double            *d_u0     = nullptr; /* [n_bins * n_core] initial E/V */
    const double            *d_u_sol  = nullptr; /* [n_bins * n_core] converged PCG solution */
    const double            *d_invM   = nullptr; /* [n_bins * n_core] diagonal preconditioner */
    double                  *d_u_warm = nullptr; /* [n_bins * n_core] writable warm initial guess */
    int                      n_core   = 0;
    int                      n_edges  = 0;
    int                      n_bins   = 0;
    double                   dt_w     = 0.0;
};

/* Optional external warm-start callback interface (nullptr in all classical calls). */
struct CrImplicitWarmStartHooks {
    void *ctx = nullptr;
    void (*prepare_window)(void *ctx, MPI_Comm comm, double e_cr_tot_now,
                           bool *want_warm_out, bool *collect_sample_out, bool *need_xval_out) = nullptr;
    bool (*predict_warm_dev)(void *ctx, const CrImplicitDevView *dv) = nullptr;
    /* Optional verified residual tolerance for neural-accelerated bins that pass the exact SPD
     * residual check (r2_warm < r2_cold). Returns <= 0.0 (or nullptr) for exact 1e-7 PCG. */
    double (*get_surrogate_rtol)(void *ctx) = nullptr;
    void (*after_solve_dev)(void *ctx, const CrImplicitDevView *dv,
                            bool do_xval, bool do_sample) = nullptr;
    void (*finish_window)(void *ctx, MPI_Comm comm, uint64_t topo_epoch, double e_cr_tot_now) = nullptr;
};

struct CrImplicitWindowResult {
    bool                               valid          = false;
    int                                n_local_gas    = 0;
    int                                n_bins         = 0;
    int                                max_pcg_iters  = 0;
    int                                sum_pcg_iters  = 0;
    int                                warm_bins_used = 0;
    double                             max_rel_res    = 0.0;
    double                             max_donor_bind = 0.0;
    double                             dE_cr_loc      = 0.0;
    double                             dE_cr_glob     = 0.0;
    double                             dE_adiab_glob  = 0.0;
    double                             dE_heat_glob   = 0.0;
    std::vector<CrImplicitParticleKey> core_keys;    /* [n_local_gas]: key-verified commit guard */
    std::vector<double>                cr_e_new;     /* [n_local_gas * n_bins]: evolved extensive CR energy */
    std::vector<double>                cr_n_new;     /* [n_local_gas * n_bins]: evolved CR number (SPECTRUM) */
    std::vector<double>                cr_f_new;     /* [n_local_gas * n_bins * 3]: evolved field-aligned M1 CR flux */
    std::vector<double>                du_cr_heat;   /* [n_local_gas]: specific gas heating from CR streaming */
};

enum CrImplicitVetoReason : int {
    CR_IMP_VETO_NONE          = 0,
    CR_IMP_VETO_DT_OR_COMOV   = 1,
    CR_IMP_VETO_FENCE_OR_RHO  = 2,
    CR_IMP_VETO_MAX_CORE      = 3,
    CR_IMP_VETO_STRANG1       = 4,
    CR_IMP_VETO_PCR_RATIO     = 5,
    CR_IMP_VETO_PCR_IMPULSE   = 6,
    CR_IMP_VETO_PCG_BREAKDOWN = 7,
    CR_IMP_VETO_PCG_NOCONV    = 8,
    CR_IMP_VETO_DONOR_UNSET   = 9,
    CR_IMP_VETO_DONOR_BIND    = 10,
    CR_IMP_VETO_NEG_OUTPUT    = 11,
    CR_IMP_VETO_STRANG2       = 12,
    CR_IMP_VETO_NONSLAB_COMP  = 13,
    CR_IMP_VETO_NONDIFFUSIVE_FLUX = 14
};

/* Lifecycle & diagnostics */
void cr_implicit_schur_reset_stats(void);
void cr_implicit_schur_finalize(void);
void cr_implicit_schur_get_stats(uint64_t *calls, uint64_t *vetoes, uint64_t *pcg_iters_tot,
                                 double *max_rel_res_seen, double *eval_ms, int *last_veto_reason,
                                 uint64_t *warm_bins_tot = nullptr, uint64_t *sum_pcg_iters_tot = nullptr);

/* Collective full-spectrum CR implicit Mimetic D^T W D + Strang solver.
 * hooks: nullptr for strictly classical solve (zero ML dependency).
 * transport_only_subcycle: true for standalone TRANSPORT_SUBCYCLE (skips CR_cooling_and_losses
 * and adiabatic work which cooling_parent_routine / hydro kicks handle separately, enables
 * full periodic box CSR wrapping, and skips super-step-only dynamical P_CR veto). */
bool cr_implicit_schur_solve_window_collective(MPI_Comm comm,
                                               uint64_t topo_epoch,
                                               double dt_w,
                                               const int *core_gas_idx, int n_core_gas_loc,
                                               const double *core_rho_end,
                                               const double *v_com,
                                               CrImplicitWindowResult &res_out,
                                               double a0 = 1.0,
                                               double a1 = 1.0,
                                               double H_mid = 0.0,
                                               const CrImplicitWarmStartHooks *hooks = nullptr,
                                               bool transport_only_subcycle = false);

/* Standalone Classical TRANSPORT_SUBCYCLE accelerator for COSMIC_RAY_FLUID (including
 * full-spectrum CRFLUID_EVOLVE_SPECTRUM). Zero ML dependency. Strictly collective on
 * MPI_COMM_WORLD; returns true iff the full CR subcycle step succeeded and committed,
 * or false with zero state mutation to fall back cleanly to native TRANSPORT_SUBCYCLE. */
bool cr_implicit_try_transport_subcycle_step(bool (*skip_cell_fn)(int) = nullptr);

/* Strictly MPI-free pre-validation of commit inputs before any P[]/CellP[] write. */
bool cr_implicit_schur_prevalidate_commit(const int *p_idx, int ng,
                                          const CrImplicitWindowResult *cr_res,
                                          int n_bins,
                                          const CrImplicitParticleKey *cc_keys, int n_cc_keys,
                                          const double *cc_cell_e_glob,
                                          const double *cc_cell_n_glob,
                                          const double *cr_e_cross_bin_glob,
                                          const double *cr_n_cross_bin_glob,
                                          double m_gas_committed_glob,
                                          const double *e_cr_committed_glob,
                                          const double *n_cr_committed_glob = nullptr);

/* Strictly MPI-free, key-verified, member-only commit helper.
 * Precondition: all ng entries of p_idx[] must be distinct (required for OpenMP-parallel writes to CellP[]).
 * If dt_for_rate > 0, preserves effective DtCosmicRayEnergy = (e_new - e_old) / dt_for_rate
 * (and DtCosmicRay_Number_in_Bin) for downstream GALSF CR timestep evaluation instead of zeroing. */
bool cr_implicit_schur_apply_window_commit(const int *p_idx, int ng,
                                           const CrImplicitWindowResult *cr_res,
                                           const CrImplicitParticleKey *cc_keys, int n_cc_keys,
                                           const double *cc_cell_e_glob,
                                           const double *cc_cell_n_glob,
                                           const double *cr_e_cross_bin_glob,
                                           const double *cr_n_cross_bin_glob,
                                           double m_gas_committed_glob,
                                           const double *e_cr_committed_glob,
                                           double dt_for_rate = 0.0,
                                           const double *n_cr_committed_glob = nullptr);

/* Strictly MPI-free recovery helper replaying cross-cut CR E+N credits after abort.
 * Requires global eligible energy/number totals (e_cr_rec_glob, n_cr_rec_glob) so negative
 * debits apply ONE common global factor across all MPI ranks instead of debiting per rank. */
bool cr_implicit_schur_replay_crosscut_recovery(const int *p_idx, int ng,
                                                int n_bins,
                                                const double *cr_e_rec_glob,
                                                const double *cr_n_rec_glob,
                                                double m_gas_rec_glob,
                                                const double *e_cr_rec_glob,
                                                const double *n_cr_rec_glob = nullptr);

#endif /* CR_IMPLICIT_SCHUR_CORE && COSMIC_RAY_FLUID */

#endif /* GIZMO_CR_IMPLICIT_SCHUR_H */
