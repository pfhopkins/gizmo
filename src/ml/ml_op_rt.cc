/* ============================================================================
 * GIZMO-ML Composable Multi-Band M1 Radiation-Transfer Super-Step Operator
 * (`src/ml/ml_op_rt.cc`)
 *
 * Compiled as a GPU_OBJ (`nvcc_wrapper` / HIP / OpenMP). Strictly IC-agnostic
 * and MPI-free at commit; 0 bytes added to P[]/CellP[].
 * ============================================================================ */

#include <Kokkos_Core.hpp>
#include "../declarations/gpu_all_mirror.h"
#include "../declarations/allvars.h"
#include "../core/proto.h"

#ifdef ML_NEURAL_POTENTIAL

#include "ml_op_rt.h"
#ifdef RADTRANSFER
#include "../radiation/rt_functions.h"
#endif

#include <cmath>

int g_ml_rt_op_mode_param = 0;

void ml_op_rt_set_mode(int mode)
{
    g_ml_rt_op_mode_param = (mode != 0) ? 1 : 0;
}

bool ml_op_rt_init(void)
{
    return true;
}

void ml_op_rt_finalize(void)
{
}

bool ml_op_rt_standalone_enabled(void)
{
    /* Standalone ML replacement of ~30-flop closed-form rt_chem.cc is disabled;
     * reserved for future expensive multi-group / non-equilibrium RT chemistry. */
    return false;
}

#ifdef RADTRANSFER
bool ml_op_rt_eval_superstep_batch(const int *p_idx, int ng, double dt_w,
                                   const double *rad_e_cross_band_glob,
                                   double m_gas_committed_glob)
{
    if(ng <= 0) {return true;}
    if(!p_idx || !(dt_w > 0.0) || !std::isfinite(dt_w)) {return false;}

#if defined(RT_EVOLVE_ENERGY)
    const bool has_credit = (rad_e_cross_band_glob != nullptr);
    bool any_nz = false;
    if(has_credit) {
        for(int b = 0; b < N_RT_FREQ_BINS; b++) {
            if(!std::isfinite(rad_e_cross_band_glob[b])) {return false;}
            if(rad_e_cross_band_glob[b] != 0.0) {any_nz = true;}
        }
        if(any_nz && !(m_gas_committed_glob > 1.0e-30 && std::isfinite(m_gas_committed_glob))) {
            return false;
        }
    }

    /* Pass 1 (fail-closed): validate that every cell & frequency band stays >= 0
     * and finite BEFORE mutating any cell state (zero silent clamping!). */
    if(any_nz) {
        for(int g = 0; g < ng; g++) {
            const int i = p_idx[g];
            if(i < 0 || i >= N_gas || P[i].Type != 0 || !(P[i].Mass > 0.0)) {continue;}
            const double w = (double)P[i].Mass / m_gas_committed_glob;
            for(int b = 0; b < N_RT_FREQ_BINS; b++) {
                const double e_new = (double)CellP[i].Rad_E_gamma[b] + w * rad_e_cross_band_glob[b];
                if(!std::isfinite(e_new) || e_new < 0.0) {return false;}
            }
        }
    }

    /* Pass 2: conservatively apply pre-reduced global cross-cut per-band photon credits,
     * clear stale pre-window flux rates (NEVER integrate stale Dt_Rad_E_gamma across dt_w
     * and NEVER mutate post-projection Vel / InternalEnergy!), synchronize predicted fields,
     * and refresh Eddington tensors. */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(ng >= 64)
#endif
    for(int g = 0; g < ng; g++) {
        const int i = p_idx[g];
        if(i < 0 || i >= N_gas || P[i].Type != 0 || !(P[i].Mass > 0.0)) {continue;}
        const double w = any_nz ? ((double)P[i].Mass / m_gas_committed_glob) : 0.0;
        for(int b = 0; b < N_RT_FREQ_BINS; b++) {
            const double e_new = any_nz
                ? ((double)CellP[i].Rad_E_gamma[b] + w * rad_e_cross_band_glob[b])
                : (double)CellP[i].Rad_E_gamma[b];
            CellP[i].Rad_E_gamma[b]      = (MyFloat)e_new;
            CellP[i].Rad_E_gamma_Pred[b] = (MyFloat)e_new;
            CellP[i].Dt_Rad_E_gamma[b]   = 0;
#ifdef RT_EVOLVE_FLUX
            for(int d = 0; d < 3; d++) {
                CellP[i].Rad_Flux_Pred[b][d] = CellP[i].Rad_Flux[b][d];
                CellP[i].Dt_Rad_Flux[b][d]   = 0;
            }
#endif
        }
        rt_eddington_update_calculation(i, P, CellP);
    }
#else
    (void)rad_e_cross_band_glob;
    (void)m_gas_committed_glob;
#endif
    return true;
}
#endif /* RADTRANSFER */

#endif /* ML_NEURAL_POTENTIAL */
