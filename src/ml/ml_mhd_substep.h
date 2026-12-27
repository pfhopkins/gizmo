/* ============================================================================
 * GPU-Resident Ideal MFM-MHD Super-Stepping Operator
 * (`src/ml/ml_mhd_substep.{h,cc}`)
 *
 * Strictly geometry- and IC-agnostic, 0 bytes added to P[]/CellP[], compiled
 * as GPU_OBJ (CUDA / HIP / OpenMP). Strictly respects the Engine 2 member
 * write-fence (never writes non-member exterior cells) and single-owner face
 * accounting (cross-cut core/exterior faces are owned exclusively by the
 * native cross-cut flux ledger; interior core/core faces are owned here).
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
    bool                       valid          = false;
    bool                       used_hlld      = false;
    int                        n_local_gas    = 0;
    int                        n_substeps     = 0;
    double                     max_divb_ratio = 0.0;
    double                     dE_mag_loc     = 0.0;
    double                     dE_mag_glob    = 0.0;
    double                     v_tot_glob     = 0.0;
    std::vector<MlParticleKey> core_keys;    /* [n_local_gas]: key-verified commit guard */
    std::vector<double>        vb_new;       /* [n_local_gas * 3]: evolved conserved V*B */
    std::vector<double>        phi_new;      /* [n_local_gas]: evolved mass-weighted Phi (m*phi) */
    std::vector<double>        divb_new;     /* [n_local_gas]: evolved or preserved cell divB */
    std::vector<double>        dv_mhd;       /* [n_local_gas * 3]: HLLD Lorentz velocity delta */
    std::vector<double>        du_mhd;       /* [n_local_gas]: HLLD magnetic thermal delta */
};

/* Lifecycle & diagnostics */
bool ml_op_mhd_init(void);
void ml_op_mhd_reset_stats(void);
void ml_op_mhd_finalize(void);
void ml_op_mhd_get_stats(uint64_t *calls, uint64_t *hlld_calls, uint64_t *induct_calls,
                         uint64_t *substeps_tot, uint64_t *vetoes,
                         double *max_divb_seen, double *eval_ms,
                         uint64_t *nn_calls = nullptr, int *published_out = nullptr,
                         int *xval_out = nullptr, double *val_rmse_out = nullptr,
                         double *train_ms_out = nullptr);

/* Collective pre-projection ideal MFM-MHD super-step operator.
 * Runs BEFORE ss_project_collective_conservation() so Lorentz increments (when
 * HLLD or SO(3)-equivariant Neural MHD runs) and exact dE_mag_glob enter total
 * energy conservation cleanly. */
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
                                       MlMhdWindowResult &res_out,
                                       double a0 = 1.0,
                                       double a1 = 1.0,
                                       double H0 = 0.0,
                                       bool use_neural = false,
                                       uint64_t topo_epoch = 0ULL);

/* Compute exact collective magnetic energy change caused by applying cross-cut
 * exterior magnetic flux cc_mhd_b_glob[0..2] volume-weighted to committed core
 * cells, so energy closure accounts for boundary magnetic energy exactly. */
double ml_op_mhd_compute_crosscut_demag_collective(MPI_Comm comm,
                                                   const int *p_idx, int ng,
                                                   const MlMhdWindowResult *mhd_res,
                                                   const double *cc_mhd_b_glob,
                                                   double v_gas_committed_glob,
                                                   double rho_scale = 1.0);

/* Strictly MPI-free, key-verified, member-only commit helper. Returns false
 * (fail-closed) on any local slot or key mismatch instead of silently dropping
 * the MHD state update. */
bool ml_op_mhd_apply_window_commit(const int *p_idx, int ng,
                                   const MlMhdWindowResult *mhd_res,
                                   const double *cc_mhd_b_glob,
                                   double v_gas_committed_glob);

/* Strictly MPI-free recovery helper replaying the Included prefix of harvested
 * cross-cut magnetic flux onto restored core gas cells after a mid-window abort. */
void ml_op_mhd_replay_crosscut_recovery(const int *p_idx, int ng,
                                        const double *cc_mhd_rec_glob,
                                        double v_gas_rec_glob);

#endif /* ML_SUPERSTEP && MAGNETIC && !GIZMO_ML_STANDALONE_TEST */

#endif /* GIZMO_ML_MHD_SUBSTEP_H */
