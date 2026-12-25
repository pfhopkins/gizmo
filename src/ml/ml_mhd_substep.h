/* ============================================================================
 * GIZMO-ML Stage 4.5B: GPU-Resident Ideal MFM-MHD Super-Stepping Operator
 * (`src/ml/ml_mhd_substep.{h,cc}`)
 *
 * Strictly geometry- and IC-agnostic, 0 bytes added to P[]/CellP[], compiled
 * as GPU_OBJ (CUDA / HIP / OpenMP). Provides dual-regime ideal MFM-MHD
 * evolution for ML_SUPERSTEP:
 *   - Branch 1 (Sub-Shear / HLLD-Tractable Cores): Compact GPU-resident
 *     Miyoshi & Kusano (2005) 5-wave zero-mass-flux contact-frame HLLD +
 *     Dedner div(B) cleaning + dynamic Lagrangian volume evolution over
 *     exact GIZMO MFM faces (NV_T), returning exact antisymmetric 1-ring
 *     exterior ghost flux credits.
 *   - Branch 2 (Deep-Hierarchy Multi-Orbit Cores, L=10->20+): GPU-resident
 *     exact Lagrangian frozen-in co-rotation + live-spline Omega-shear
 *     induction + Dedner parabolic damping, with fail-closed OOD shear and
 *     plasma-beta guards and exact collective magnetic energy accounting.
 * ============================================================================ */

#ifndef GIZMO_ML_MHD_SUBSTEP_H
#define GIZMO_ML_MHD_SUBSTEP_H

#include <stdint.h>
#include <stddef.h>
#include <vector>
#include <mpi.h>

#if defined(ML_SUPERSTEP) && defined(MAGNETIC) && !defined(GIZMO_ML_STANDALONE_TEST)

#include "ml_op_orbital_disk.h"

struct MlMhdWindowResult {
    bool                 valid           = false;
    bool                 used_hlld       = false;
    int                  n_local_gas     = 0;
    int                  n_substeps      = 0;
    double               max_divb_ratio  = 0.0;
    double               dE_mag_loc      = 0.0;
    double               dE_mag_glob     = 0.0;
    double               v_tot_glob      = 0.0;
    std::vector<double>  vb_new;         /* [n_local_gas * 3]: evolved conserved V*B */
    std::vector<double>  phi_new;        /* [n_local_gas]: evolved GIZMO mass-weighted Phi (m*phi) */
    std::vector<double>  divb_new;       /* [n_local_gas]: evolved cell divB */
    /* Rank-local 1-ring exterior ghost return credits (Branch 1 HLLD only) */
    std::vector<int>           ext_ghost_idx;
    std::vector<MlParticleKey> ext_ghost_keys;
    std::vector<double>        ext_ghost_dVB;   /* [n_ext * 3] */
    std::vector<double>        ext_ghost_dPhi;  /* [n_ext] mass-weighted delta Phi */
};

/* Lifecycle & diagnostics */
void ml_op_mhd_reset_stats(void);
void ml_op_mhd_finalize(void);
void ml_op_mhd_get_stats(uint64_t *calls, uint64_t *hlld_calls, uint64_t *induct_calls,
                         uint64_t *substeps_tot, uint64_t *vetoes,
                         double *max_divb_seen, double *eval_ms);

/* Collective pre-projection ideal MFM-MHD super-step operator.
 * Runs BEFORE ss_project_collective_conservation() so dE_mag_glob enters exact
 * total energy conservation T + W + U + E_mag - Q_cool - W_ext == E_0, and any
 * fail-closed guard cleanly rolls back at t_0 (bitwise restore). */
bool ml_op_mhd_solve_window_collective(MPI_Comm comm,
                                       double dt_w,
                                       const double x_c0[3], const double v_c0[3],
                                       const double x_c1[3],
                                       const double disk_axis[3],
                                       double r_cut,
                                       const MlSsMonopoleSpline &sp_gas,
                                       bool allow_orbital_induction,
                                       const int *core_gas_idx, int n_core_gas_loc,
                                       const double *core_pos_end,
                                       const double *core_vel_end,
                                       const double *core_u_end,
                                       MlMhdWindowResult &res_out);

/* Strictly MPI-free commit helper applying evolved interior MHD state,
 * cross-cut exterior magnetic flux credits, and Branch-1 1-ring ghost returns. */
bool ml_op_mhd_apply_window_commit(const int *p_idx, int ng,
                                   const MlMhdWindowResult *mhd_res,
                                   const double *cc_mhd_b_glob,
                                   double v_gas_committed_glob);

#endif /* ML_SUPERSTEP && MAGNETIC && !GIZMO_ML_STANDALONE_TEST */

#endif /* GIZMO_ML_MHD_SUBSTEP_H */
