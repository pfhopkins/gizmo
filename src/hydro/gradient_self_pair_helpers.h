/* hydro/gradient_self_pair_helpers.h — Header-clean inline helpers for
 * pair accumulations inside hydro/gradient_functions.h that divide by r when
 * gradient_pair_separation intentionally lets the self-pair (j == i, r == 0)
 * pass through (KERNEL_CRK_FACES and HYDRO_SPH). */

#pragma once

#include "../math_types/vec3.h"

#ifndef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline
#endif

/* Mode-6 quasi-Lagrangian glass regularization kernel dp / r^3.
 * Under KERNEL_CRK_FACES, j == i (r == 0, dp == 0) enters gradient_pair_evaluate
 * so m0 accumulates V_i * W(0); without r > 0, 0.0 / 0.0 = NaN poisons GlassAcc
 * and silently disables HYDRO_FIX_MESH_MOTION == 6 steering. */
KOKKOS_INLINE_FUNCTION
Vec3<double> gradient_glass_acc_pair_term(const Vec3<double>& dp, double r)
{
    if(!(r > 0.0)) {
        return {};
    }
    const double inv_r3 = 1.0 / (r * r * r);
    return dp * inv_r3;
}

/* SPH MHD radial kernel-derivative weight m_j * (dW_i/dr) / r.
 * Under HYDRO_SPH, j == i (r == 0, dwk_i == 0) enters gradient_pair_evaluate;
 * without r > 0, 0.0 / 0.0 = NaN poisons DtB and divB on every SPH+MHD cell. */
KOKKOS_INLINE_FUNCTION
double gradient_sph_mhd_dwk_over_r(double mass_j, double dwk_i, double r)
{
    return (r > 0.0) ? (mass_j * dwk_i / r) : 0.0;
}
