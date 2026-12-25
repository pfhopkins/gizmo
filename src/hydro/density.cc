#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../declarations/allvars.h"
#include "../core/proto.h"
#include "../mesh/kernel.h"
#include "../mesh/mesh_motion.h"
#include "../mesh/neighbor_list.h"
#include "../mesh/sfc_tiles.h"
#include "../mesh/ghost_symlist_lifecycle.h"
#include "../system/gpu_particles_arena.h"

/*! \file density.c
 *  \brief hydro kernel size and neighbor determination, volumetric quantities calculated
 *
 *  This file contains the "first hydro loop", where the gas densities and some
 *  auxiliary quantities are computed.  There is also functionality that corrects the kernel length if needed.
 */
/*!
 * This file was originally part of the GADGET3 code developed by Volker Springel.
 * The code has been modified substantially (condensed, different criteria for kernel lengths, optimizatins,
 * rewritten parallelism, new physics included, new variable/memory conventions added, fundamentally different
 * criteria and conditioning and calcuilations actually being done for the modular hydro solvers)
 * by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */


/* density() and density_isactive() live in hydro/density_loop.cc. The
 * cellcorrections routines remain here as peer step-phase entries. */


/* Routines for a loop after the iterative density loop needed to find neighbors, etc, once all have converged, to apply additional correction terms to the cell volumes and faces (for those needed -before- the gradients loop because they alter primitive quantities needed for gradients, such as particle densities, pressures, etc.)
    This was written by Phil Hopkins (phopkins@caltech.edu) for GIZMO. */
#ifdef HYDRO_VOLUME_CORRECTIONS

/* The old CPU exchange scaffolding for cell corrections has been retired.
 * The modern path walks the prebuilt symmetric CSR neighbor list directly. */

/* final operations for after the updates are computed */
void cellcorrections_final_operations_and_cleanup(void)
{
    step_materialize_active();
#if defined(HYDRO_EXPLICIT_SWEPT_VOLUME) && (NUMDIMS > 1)
    if(All.Time == All.TimeBegin && RestartFlag != 2) {
#if !defined(INPUT_READ_IC_DENSITY)
        double local_vsum = 0.0;
        for(int i = 0; i < N_gas; i++) {
            if(P[i].Type == 0 && P[i].Mass > 0) {
                double v_est = (CellP[i].Volume_1 > 0) ? (double)CellP[i].Volume_1 : (double)CellP[i].Volume_0;
                local_vsum += v_est;
            }
        }
        double global_vsum = 0.0;
        MPI_Allreduce(&local_vsum, &global_vsum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        double v_box = (double)boxSize_X;
#if (NUMDIMS >= 2)
        v_box *= (double)boxSize_Y;
#endif
#if (NUMDIMS >= 3)
        v_box *= (double)boxSize_Z;
#endif
        double v_scale = (global_vsum > 0 && v_box > 0) ? (v_box / global_vsum) : 1.0;
        for(int i = 0; i < N_gas; i++) {
            if(P[i].Type == 0 && P[i].Mass > 0) {
                double v_est = (CellP[i].Volume_1 > 0) ? (double)CellP[i].Volume_1 : (double)CellP[i].Volume_0;
                CellP[i].Volume_1 = v_est * v_scale;
                CellP[i].Volume_Target = CellP[i].Volume_1;
                CellP[i].Volume_ExplicitInt = CellP[i].Volume_1;
                CellP[i].Volume_Pred = CellP[i].Volume_1;
                CellP[i].Density = P[i].Mass / CellP[i].Volume_Pred;
                refresh_eos_and_project(i, STATE_COPY_PREDICTED);
            }
        }
#else
        double local_vsum = 0.0;
        for(int i = 0; i < N_gas; i++) {
            if(P[i].Type == 0 && P[i].Mass > 0) {
                double v_est = (CellP[i].Volume_1 > 0) ? (double)CellP[i].Volume_1 : (double)CellP[i].Volume_0;
                local_vsum += v_est;
            }
        }
        double global_vsum = 0.0;
        MPI_Allreduce(&local_vsum, &global_vsum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        double v_box = (double)boxSize_X;
#if (NUMDIMS >= 2)
        v_box *= (double)boxSize_Y;
#endif
#if (NUMDIMS >= 3)
        v_box *= (double)boxSize_Z;
#endif
        double v_scale = (global_vsum > 0 && v_box > 0) ? (v_box / global_vsum) : 1.0;
        for(int i = 0; i < N_gas; i++) {
            if(P[i].Type == 0 && P[i].Mass > 0) {
                double v_est = (CellP[i].Volume_1 > 0) ? (double)CellP[i].Volume_1 : (double)CellP[i].Volume_0;
                CellP[i].Volume_1 = v_est * v_scale;
                CellP[i].Volume_Target = CellP[i].Volume_1;
                if(CellP[i].Volume_ExplicitInt > 0) {
                    CellP[i].Volume_Pred = CellP[i].Volume_ExplicitInt;
                    CellP[i].Density = P[i].Mass / CellP[i].Volume_Pred;
                    refresh_eos_and_project(i, STATE_COPY_PREDICTED);
                }
            }
        }
#endif
        gizmo_hydro_corridor_refresh_ghost_values("post_cellcorrections"); /* the normalised start volumes reach the ghosts and the device copy too */
        gpu_particles_arena_refresh_from_host(NumPart, P, CellP, "cellcorrections_swept_vol");
        return;
    }
#ifdef HYDRO_DGCL_REG_ALPHA
    {
        double local_vsum = 0.0;
        for(int i = 0; i < N_gas; i++) {
            if(P[i].Type == 0 && P[i].Mass > 0) {
                double v_est = (CellP[i].Volume_1 > 0) ? (double)CellP[i].Volume_1 : (double)CellP[i].Volume_0;
                local_vsum += v_est;
            }
        }
        double global_vsum = 0.0;
        MPI_Allreduce(&local_vsum, &global_vsum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        double v_box = (double)boxSize_X;
#if (NUMDIMS >= 2)
        v_box *= (double)boxSize_Y;
#endif
#if (NUMDIMS >= 3)
        v_box *= (double)boxSize_Z;
#endif
        double v_scale = (global_vsum > 0 && v_box > 0) ? (v_box / global_vsum) : 1.0;
        for(int i = 0; i < N_gas; i++) {
            if(P[i].Type == 0 && P[i].Mass > 0) {
                double v_est = (CellP[i].Volume_1 > 0) ? (double)CellP[i].Volume_1 : (double)CellP[i].Volume_0;
                CellP[i].Volume_1 = v_est * v_scale;
                CellP[i].Volume_Target = CellP[i].Volume_1;
            }
        }
    }
#endif
#elif defined(HYDRO_NORMALIZE_VOLUME_1)
    {
        double local_vsum = 0.0;
        for(int i = 0; i < N_gas; i++) {
            if(P[i].Type == 0 && P[i].Mass > 0) {
                double v_est = (CellP[i].Volume_1 > 0) ? (double)CellP[i].Volume_1 : (double)CellP[i].Volume_0;
                local_vsum += v_est;
            }
        }
        double global_vsum = 0.0;
        MPI_Allreduce(&local_vsum, &global_vsum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        double v_box = (double)boxSize_X;
#if (NUMDIMS >= 2)
        v_box *= (double)boxSize_Y;
#endif
#if (NUMDIMS >= 3)
        v_box *= (double)boxSize_Z;
#endif
        double v_scale = (global_vsum > 0 && v_box > 0) ? (v_box / global_vsum) : 1.0;
        for(int i = 0; i < N_gas; i++) {
            if(P[i].Type == 0 && P[i].Mass > 0) {
                double v_est = (CellP[i].Volume_1 > 0) ? (double)CellP[i].Volume_1 : (double)CellP[i].Volume_0;
                CellP[i].Volume_1 = v_est * v_scale;
            }
        }
    }
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for (int _apl = 0; _apl < (int)ActiveParticleList.size(); _apl++) { int i = ActiveParticleList[_apl]; /* check all active elements */
        if(GasGrad_isactive(i, P, CellP)) /* only cells eligible for gradients and hydro */
        {
#if defined(HYDRO_EXPLICIT_SWEPT_VOLUME) && (NUMDIMS > 1)
            {
                const double v_use = (CellP[i].Volume_Pred > 0 && isfinite(CellP[i].Volume_Pred))
                                     ? (double)CellP[i].Volume_Pred
                                     : (double)CellP[i].Volume_ExplicitInt;
                if(v_use > 0) {
                    CellP[i].Density = P[i].Mass / v_use;
                }
            }
            refresh_eos_and_project(i, STATE_COPY_PREDICTED);
#else
            if(CellP[i].Volume_1 > 0) {CellP[i].Density = P[i].Mass / CellP[i].Volume_1;} else {CellP[i].Volume_1 = CellP[i].Volume_0;} // set the updated density. other variables that need volumes will all scale off this, so we can rely on it to inform everything else [if bad value here, revert to the 0th-order volume quadrature]
            refresh_eos_and_project(i, STATE_COPY_PREDICTED);
#endif
        }}
#if defined(HYDRO_EXPLICIT_SWEPT_VOLUME) || defined(HYDRO_EXACT_FACE_CLOSURE)
    gizmo_hydro_corridor_refresh_ghost_values("post_cellcorrections");
    gpu_particles_arena_refresh_from_host(NumPart, P, CellP, "cellcorrections_swept_vol");
#endif
}

/* cellcorrections_calc() moved to hydro/cellcorrections_loop.cc. The final
 * per-active closure (Density = Mass/Volume_1 + set_eos_pressure) remains
 * here as cellcorrections_final_operations_and_cleanup above; the toplevel
 * calls it after the runner dispatch. */

#endif // parent if statement for all code in the HYDRO_VOLUME_CORRECTIONS block
