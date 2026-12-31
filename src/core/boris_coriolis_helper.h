/* boris_coriolis_helper.h -- pure per-particle shearing-sheet Boris Coriolis helper.
 *
 * Shared between core/accel.cc (native shearing_sheet_coriolis_boris) and any
 * caller needing the exact effective Coriolis acceleration matching GIZMO's
 * Boris step. Zero ML dependencies.
 */
#pragma once

#ifndef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline
#endif

KOKKOS_INLINE_FUNCTION
void shearing_sheet_coriolis_boris_accel(double u_x, double u_ph,
                                         double acc_non_cor_x, double acc_non_cor_ph,
                                         double dt, double omega,
                                         double *coriolis_x_out, double *coriolis_ph_out)
{
    if(dt <= 0.0) /* dt -> 0 limit: explicit force on velocity */
    {
        *coriolis_x_out  = 2.0 * omega * u_ph;
        *coriolis_ph_out = -2.0 * omega * u_x;
    }
    else
    {
        const double vm_x  = u_x  + 0.5 * dt * acc_non_cor_x;
        const double vm_ph = u_ph + 0.5 * dt * acc_non_cor_ph;
        const double t = omega * dt;
        const double s = 2.0 * t / (1.0 + t * t); /* rotation by 2 Omega dt */
        const double vt_x  = vm_x  + t * vm_ph;
        const double vt_ph = vm_ph - t * vm_x;
        *coriolis_x_out  =  s * vt_ph / dt;
        *coriolis_ph_out = -s * vt_x  / dt;
    }
}
