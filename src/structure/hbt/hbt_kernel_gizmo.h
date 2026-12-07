#ifndef HBT_KERNEL_GIZMO_H
#define HBT_KERNEL_GIZMO_H
/* The run's softened pair potential (kernel_gravity of mesh/kernel.h, mode -1) as the kernel functor of
   hbt_unbind_core.h: potential of a unit mass at distance r for kernel radius h, G = 1. h = 0 gives the Newtonian
   potential and needs r > 0 (coincident unsoftened particles give an infinite potential, which hbt_unbind reports as
   status 2). Callable on the host and the device (kernel_gravity is GIZMO_GPU_FUNCTION). Include after mesh/kernel.h. */

#ifndef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline
#endif

struct hbt_gizmo_pair_potential
{
    KOKKOS_INLINE_FUNCTION double operator()(double r, double h) const
    {
        if(h > 0 && r < h) {const double hinv = 1. / h; return kernel_gravity(r * hinv, hinv, hinv * hinv * hinv, -1);}
        return -1. / r;
    }
};

#endif
