/* ============================================================================
 * GIZMO-ML Composable Multi-Band M1 Radiation Commit Helper (`src/ml/ml_op_rt.cc`)
 *
 * Compiled as a GPU_OBJ (`nvcc_wrapper` / HIP / OpenMP). Strictly IC-agnostic
 * and MPI-free at commit; 0 bytes added to P[]/CellP[].
 * ============================================================================ */

#include <Kokkos_Core.hpp>
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"

#if defined(ML_NEURAL_POTENTIAL) && defined(RADTRANSFER)

#include "ml_op_rt.h"
#include "../radiation/rt_functions.h"

#include <cmath>

bool ml_op_rt_eval_superstep_batch(const int *p_idx, int ng,
                                   const double *rad_e_cross_band_glob,
                                   double m_gas_committed_glob,
                                   const double *e_rad_committed_glob)
{
    if(ng <= 0) {return true;}
    if(!p_idx) {return false;}

#if defined(RT_EVOLVE_ENERGY)
    const bool has_credit = (rad_e_cross_band_glob != nullptr);
    bool any_pos = false, any_neg = false;
    if(has_credit) {
        for(int b = 0; b < N_RT_FREQ_BINS; b++) {
            const double c_b = rad_e_cross_band_glob[b];
            if(!std::isfinite(c_b)) {return false;}
            if(c_b > 0.0) {any_pos = true;}
            else if(c_b < 0.0) {
                any_neg = true;
                if(!e_rad_committed_glob || !std::isfinite(e_rad_committed_glob[b]) ||
                   !(e_rad_committed_glob[b] > 1.0e-30) || (e_rad_committed_glob[b] + c_b < 0.0)) {
                    return false;
                }
            }
        }
        if(any_pos && !(m_gas_committed_glob > 1.0e-30 && std::isfinite(m_gas_committed_glob))) {
            return false;
        }
    }

    /* Pass 1 (fail-closed): validate non-negativity and finiteness across all local cells & bands
     * before mutating any cell state (zero silent clamping). */
    if(any_pos || any_neg) {
        for(int g = 0; g < ng; g++) {
            const int i = p_idx[g];
            if(i < 0 || i >= N_gas || P[i].Type != 0 || !(P[i].Mass > 0.0)) {continue;}
            const double wm = any_pos ? ((double)P[i].Mass / m_gas_committed_glob) : 0.0;
            for(int b = 0; b < N_RT_FREQ_BINS; b++) {
                const double c_b = rad_e_cross_band_glob[b];
                const double e0  = (double)CellP[i].Rad_E_gamma[b];
                double dE = 0.0;
                if(c_b > 0.0) {dE = wm * c_b;}
                else if(c_b < 0.0) {dE = (e0 / e_rad_committed_glob[b]) * c_b;}
                const double e_new = e0 + dE;
                if(!std::isfinite(e_new) || e_new < 0.0) {return false;}
            }
        }
    }

    /* Pass 2: conservatively apply pre-reduced per-band photon credits, clear stale pre-window
     * flux rates, synchronize predicted radiation fields, and refresh Eddington tensors. */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(ng >= 64)
#endif
    for(int g = 0; g < ng; g++) {
        const int i = p_idx[g];
        if(i < 0 || i >= N_gas || P[i].Type != 0 || !(P[i].Mass > 0.0)) {continue;}
        const double wm = any_pos ? ((double)P[i].Mass / m_gas_committed_glob) : 0.0;
        for(int b = 0; b < N_RT_FREQ_BINS; b++) {
            const double e0 = (double)CellP[i].Rad_E_gamma[b];
            double dE = 0.0;
            if(has_credit) {
                const double c_b = rad_e_cross_band_glob[b];
                if(c_b > 0.0) {dE = wm * c_b;}
                else if(c_b < 0.0) {dE = (e0 / e_rad_committed_glob[b]) * c_b;}
            }
            const double e_new = e0 + dE;
            CellP[i].Rad_E_gamma[b]      = (MyFloat)e_new;
            CellP[i].Rad_E_gamma_Pred[b] = (MyFloat)e_new;
            CellP[i].Dt_Rad_E_gamma[b]   = 0;
#ifdef RT_EVOLVE_FLUX
            for(int d = 0; d < 3; d++) {
                CellP[i].Rad_Flux_Pred[b][d] = CellP[i].Rad_Flux[b][d];
#if !defined(RT_COMPGRAD_EDDINGTON_TENSOR)
                CellP[i].Dt_Rad_Flux[b][d]   = 0;
#endif
            }
#endif
        }
        rt_eddington_update_calculation(i, P, CellP);
    }
#else
    (void)rad_e_cross_band_glob;
    (void)m_gas_committed_glob;
    (void)e_rad_committed_glob;
#endif
    return true;
}

#endif /* ML_NEURAL_POTENTIAL && RADTRANSFER */
