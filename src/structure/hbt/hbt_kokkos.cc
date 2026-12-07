/* SUBFIND_HBT: the Kokkos kernels of the unbinding (tree walk, direct sum, binding energies) with the run's pair
   potential on Kokkos::DefaultExecutionSpace. A device translation unit (GPU_OBJS): compiled by the device compiler
   where there is one, so the kernels run on the device; the callers (hbt_subfind.cc) are host code. */
#include <Kokkos_Core.hpp>
#include <mpi.h>
#include <stdio.h>
#include <math.h>
#include "../../declarations/gpu_all_mirror.h"   /* MUST precede allvars.h */
#include "../../declarations/allvars.h"
#include "../../core/proto.h"

#if defined(FOF) && defined(SUBFIND_HBT)
#include "../../mesh/kernel.h"
#include "hbt_unbind_core.h"
#include "hbt_kernel_gizmo.h"
#include "hbt_kokkos_kernels.h"

typedef hbt_kokkos_backend<hbt_gizmo_pair_potential, Kokkos::DefaultExecutionSpace> hbt_gizmo_backend_impl;

void hbt_gizmo_kokkos_backend::tree_sum(const hbt_tree_view &t, long nsrc, const double *xt, const double *ht, const long *self, long ntgt, double theta2, double *res) const
{
    GIZMO_GPU_ENSURE_ALL_FRESH();
    hbt_gizmo_backend_impl b; b.tree_sum(t, nsrc, xt, ht, self, ntgt, theta2, res);
}

void hbt_gizmo_kokkos_backend::direct_sum(const double *sx, const double *sm, const double *sh, const long *sid, long nsrc, const double *xt, const double *ht, const long *self, long ntgt, double box, double *res) const
{
    GIZMO_GPU_ENSURE_ALL_FRESH();
    hbt_gizmo_backend_impl b; b.direct_sum(sx, sm, sh, sid, nsrc, xt, ht, self, ntgt, box, res);
}

long hbt_gizmo_kokkos_backend::energies(const double *pos, const double *vel, const double *utherm, const double *pot, long n, const double *cm, const double *vcm, const hbt_unbind_params &par, double *energy) const
{
    GIZMO_GPU_ENSURE_ALL_FRESH();
    hbt_gizmo_backend_impl b; return b.energies(pos, vel, utherm, pot, n, cm, vcm, par, energy);
}

#endif
