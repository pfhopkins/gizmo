#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>

#include <Kokkos_Core.hpp>
#include "../declarations/gpu_all_mirror.h" /* MUST precede allvars.h for GPU_OBJS TUs */
#include "../declarations/allvars.h"
#include "../core/proto.h"

#ifdef HYDRO_DIFFERENTIABLE
#include "differentiable_hydro_mhd.h"

namespace {

using gizmo_diff::DiffConfig;
using gizmo_diff::DtMode;

static bool DiffEngineInitialized = false;          /*!< tracks whether differentiable hydro runtime is initialized */
static std::vector<double> DiffRecordedStepDts;     /*!< recorded global timestep history for adjoint replay */

static DiffConfig build_diff_config_from_all(void)
{
    DiffConfig config;
    config.gamma = GAMMA_DEFAULT;
    config.dim = (NUMDIMS == 3) ? 3 : 2;
#ifdef MAGNETIC
    config.mhd = true;
    config.use_hlld = true;
    config.powell_source = true;
    config.dedner_damping = true;
#else
    config.mhd = false;
    config.use_hllc = true;
#endif
#ifdef HYDRO_MESHLESS_FINITE_MASS
    config.mfm_lagrangian = true;
#else
    config.mfm_lagrangian = false;
#endif
#if defined(KERNEL_FUNCTION) && (KERNEL_FUNCTION == 6)
    config.meshless_kernel = gizmo_diff::MeshlessKernel::WendlandC2;
#else
    config.meshless_kernel = gizmo_diff::MeshlessKernel::CubicSpline;
#endif
    config.limiter_mode = (All.DiffLimiterMode >= 0 && All.DiffLimiterMode <= 2) ? All.DiffLimiterMode : 1;
    config.smooth_riemann_eps = (All.DiffSmoothRiemannEps > 0.0) ? All.DiffSmoothRiemannEps : 0.0;
    config.smooth_cfl_beta = (All.DiffSmoothCflBeta > 0.0) ? All.DiffSmoothCflBeta : 0.0;
    config.cfl = (All.CourantFac > 0.0) ? All.CourantFac : 0.3;
    config.dt_mode = (All.DiffDtMode == 2) ? DtMode::AdaptiveDiff
                   : ((All.DiffDtMode == 1) ? DtMode::AdaptiveStopGrad : DtMode::Fixed);
    return config;
}

} // namespace

void gizmo_diff_init(void)
{
    if(DiffEngineInitialized) {return;}
    DiffEngineInitialized = true;
    DiffRecordedStepDts.clear();
    if(ThisTask == 0)
    {
        const DiffConfig config = build_diff_config_from_all();
        printf("HYDRO_DIFFERENTIABLE initialized: dim=%d mhd=%d limiter=%d dt_mode=%d smooth_riemann_eps=%.3g revolve_snaps=%d\n",
               config.dim, config.mhd ? 1 : 0, config.limiter_mode, static_cast<int>(config.dt_mode),
               config.smooth_riemann_eps, All.DiffRevolveSnapshots);
        fflush(stdout);
    }
}

void gizmo_diff_record_step_hook(double dt)
{
    if(!DiffEngineInitialized) {gizmo_diff_init();}
    DiffRecordedStepDts.push_back(dt);
}

void gizmo_diff_cooling_hook(int n_active, double dt)
{
    (void)n_active;
    (void)dt;
}

void gizmo_diff_finalize(void)
{
    if(!DiffEngineInitialized) {return;}
    if(ThisTask == 0)
    {
        printf("HYDRO_DIFFERENTIABLE finalized after %zu recorded steps.\n", DiffRecordedStepDts.size());
        fflush(stdout);
    }
    DiffRecordedStepDts.clear();
    DiffEngineInitialized = false;
}

#endif /* HYDRO_DIFFERENTIABLE */
