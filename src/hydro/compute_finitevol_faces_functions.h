#pragma once

/* calculate_face_area_for_cartesian_mesh is KOKKOS_INLINE_FUNCTION-defined
 * here. Include early so all consumers see
 * the device-callable definition before the compute_finitevol_faces template. */
#include "../core/predict_functions.h"

/* compute_finitevol_faces_functions.h -- MFM/MFV face-area construction as a
 * proper function template. Replaces the #include-fragment
 * hydro/compute_finitevol_faces.h.
 *
 * Templated on the caller's local struct and kernel struct types so its callers (the hydro pair in
 * hydro_core_meshless_functions.h, the constrained-gradient faces in gradient_functions.h, the first transport
 * sub-step faces in density_gpu.cc and the divergence-cleaning faces in mg_gradient_correction.cc) can pass their
 * own types without wrappers. LocalT must have NV_T; KERNEL_CRK_FACES paths
 * additionally require Tensor_CRK_Face_Corrections on both LocalT and gas_cell_data
 * (same pre-existing constraint as the old fragment).
 *
 * Outputs:
 *   Face_Area_Vec, Face_Area_Norm      (the face geometry)
 *   Vi_inv_corr, Vj_inv_corr           (=1 unless HYDRO_FACE_VOLUME_RECONSTRUCTION_CORRECTION
 *                                       trims them; callers that don't use them
 *                                       can pass a throwaway local)
 *
 * rinv is consumed only in the HYDRO_REGULAR_GRID branch; callers may safely
 * pass 0 when that flag is off.
 *
 * Requires allvars.h, kernel.h, hydro_structs.h included.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#ifndef COMPUTE_FINITEVOL_FACES_FUNCTIONS_H
#define COMPUTE_FINITEVOL_FACES_FUNCTIONS_H

#ifdef HYDRO_REGULAR_GRID
#include "regular_grid_hydro.h"
#endif

/* area-weighted face-volume factor: weights V_i, V_j by A_k = L_k^(D-1) so |A_ij| ~ wt / L_max -> O(L_min^(D-1)) */
KOKKOS_INLINE_FUNCTION
double face_area_weighted_volume(double V_i, double V_j, double L_i, double L_j)
{
#if (NUMDIMS == 3)
    double A_i = L_i * L_i, A_j = L_j * L_j;
#elif (NUMDIMS == 2)
    double A_i = L_i, A_j = L_j;
#else
    (void)L_i; (void)L_j;
    double A_i = 1.0, A_j = 1.0;
#endif
    return (V_i * A_j + V_j * A_i) / (A_i + A_j);
}

/* the kernel-gradient (RSPH) face of a pair: a scalar along dp */
template <typename KernelT>
KOKKOS_INLINE_FUNCTION
double kernel_gradient_face_area(const KernelT &kernel, double wt_i, double wt_j, double V_i, double V_j)
{
    double face_kernel = -(wt_i*V_i*kernel.dwk_i + wt_j*V_j*kernel.dwk_j) / kernel.r;
    face_kernel *= All.cf_atime * All.cf_atime;
    return face_kernel;
}

template <typename LocalT, typename CellJ, typename KernelT>
KOKKOS_INLINE_FUNCTION
void compute_finitevol_faces(
    const LocalT &local,
    const CellJ &CPj,
    const KernelT &kernel,
    double rinv,
    double r2,
    double V_i, double V_j,
    double Particle_Size_i, double Particle_Size_j,
    double cnumcrit2,
    Vec3<double> &Face_Area_Vec,
    double &Face_Area_Norm,
    double &Vi_inv_corr,
    double &Vj_inv_corr)
{
    Face_Area_Norm = 0;
    Vi_inv_corr = 1.0;
    Vj_inv_corr = 1.0;

#ifdef HYDRO_REGULAR_GRID
    (void)local;
    (void)CPj;
    (void)rinv;
    (void)r2;
    (void)V_i;
    (void)V_j;
    (void)cnumcrit2;
    Face_Area_Norm = gizmo_regular_grid::regular_grid_face_area(
        kernel.dp, All.RegularGridDx, NUMDIMS, All.cf_atime,
        Particle_Size_i, Particle_Size_j, (HYDRO_FIX_MESH_MOTION == 0), Face_Area_Vec);
#endif

#if (defined(HYDRO_MESHLESS_FINITE_MASS) || defined(HYDRO_MESHLESS_FINITE_VOLUME)) && !defined(HYDRO_REGULAR_GRID)
    double wt_i = V_i, wt_j = V_j; /* the Lanson & Vila weights, which assume h varies little between the two cells */
    /* do not use a kernel-weighted wt = V_i V_j (W_i+W_j)/(V_i W_i+V_j W_j) from moderate volume ratios: for a pair inside only one kernel
       (W_small = 0) it collapses to wt = V_small and shrinks the face by V_small/V_big */
#if (SLOPE_LIMITER_TOLERANCE != 2) && !(HYDRO_FIX_MESH_MOTION >= 5)
    /* fixed or prescribed mesh motion: limit the face-area disparity unless using the most aggressive reconstruction */
#if defined(COOLING) || (SLOPE_LIMITER_TOLERANCE == 0)
    if((fabs(V_i - V_j) / DMIN(V_i, V_j)) / NUMDIMS > 1.25) {wt_i = wt_j = 2.*V_i*V_j / (V_i + V_j);}
#else
    if((fabs(V_i - V_j) / DMIN(V_i, V_j)) / NUMDIMS > 1.50) {wt_i = wt_j = face_area_weighted_volume(V_i, V_j, Particle_Size_i, Particle_Size_j);}
#endif
#else
    /* nonlinear area-weighted disparity limiter for cell-size contrasts |ln(V_i/V_j)|/D > 0.5 (V_max/V_min > ~4.5 in 3D, the ratio
       from which the pre-f49c88412 faces were limited; at the earlier 1.25, i.e. ratios up to ~42, a small cell beside a few-to-40x
       larger neighbours took faces dominated by the neighbours' volume terms, sum_j A_ij.dx_ij ~ 20 V_i where consistent faces give
       2 D V_i, which drove a one-sided light jet cell (FIRE-3 m13h206, EXP-32..36) into an explicit-kick runaway):
       Lanson-Vila weights assume |grad h| << 1; for h_i >> h_j, linear-length weighting (V_i L_j + V_j L_i)/(L_i + L_j) still scales
       as L_i^(D-1) L_j so |A_ij| ~ wt/L_i ~ O(h_i h_j) >> O(h_j^2) in 3D. Weighting by A_k = L_k^(D-1) gives wt -> L_i L_j^(D-1),
       bounding |A_ij| to O(h_j^(D-1)) (= O(h_j^2) in 3D, identical to linear-length in 2D, exact in 1D) without collapsing to
       O(h_j^3/h_i) -> 0 as the old kernel-weighted form did. Limiting only the larger side keeps the smaller cell's weight at V_small,
       preserves exact antisymmetry (A_ji = -A_ij), and avoids any discontinuity at kernel.wk == 0 for mutual-kernel extreme contrasts. */
    if(log(DMAX(V_i, V_j) / DMIN(V_i, V_j)) / NUMDIMS > 0.5) {
        double w_area = face_area_weighted_volume(V_i, V_j, Particle_Size_i, Particle_Size_j);
        if(V_i > V_j) { wt_i = w_area; } else { wt_j = w_area; }
    }
#endif
#ifdef GENERAL_RELATIVITY
    /* GR: face-area weights as in the C/C++ GR code: centered weights only for very large volume contrasts between elements not
       mutually inside each other's kernels (kernel.wk = 0 outside a kernel) */
    if(((fabs(V_i - V_j) / DMIN(V_i, V_j)) / NUMDIMS > 5.5) && ((kernel.wk_i == 0) || (kernel.wk_j == 0))) {
        wt_i = wt_j = (V_i*Particle_Size_j + V_j*Particle_Size_i) / (Particle_Size_i + Particle_Size_j);
    } else { wt_i = V_i; wt_j = V_j; }
#endif
    Face_Area_Vec = (kernel.wk_i * wt_i * local.NV_T.matvec(kernel.dp)
                    + kernel.wk_j * wt_j * CPj.NV_T.matvec(kernel.dp))
                   * (All.cf_atime * All.cf_atime);
    Face_Area_Norm = Face_Area_Vec.norm_sq();
    double facenormal_dot_dp = dot(Face_Area_Vec, kernel.dp);

#if defined(KERNEL_CRK_FACES)
    {
        /* Tensor_CRK_Face_Corrections layout: A, B[3], (dA+A*B)[3], (dA.B+A.dB)[3][3] */
        double wk_ij  = 0.5 * (kernel.wk_i + kernel.wk_j);
        double dwk_ij = 0.5 * (kernel.dwk_i + kernel.dwk_j) / (MIN_REAL_NUMBER + kernel.r);
        double Bi_dot_dx = 0, Bj_dot_dx = 0;
        double dAi_etc_dot_dx[3] = {0}, dAj_etc_dot_dx[3] = {0};
        for(int k=0; k<3; k++) {
            Bi_dot_dx += local.Tensor_CRK_Face_Corrections[k+1] * kernel.dp[k];
            Bj_dot_dx -= CPj.Tensor_CRK_Face_Corrections[k+1] * kernel.dp[k];
            for(int k_x=0; k_x<3; k_x++) {
                dAi_etc_dot_dx[k_x] += local.Tensor_CRK_Face_Corrections[7+3*k+k_x] * kernel.dp[k];
                dAj_etc_dot_dx[k_x] -= CPj.Tensor_CRK_Face_Corrections[7+3*k+k_x] * kernel.dp[k];
            }
        }
        Face_Area_Norm = 0;
        facenormal_dot_dp = 0;
        for(int k=0; k<3; k++) {
            double Ai = -V_i*V_j * (  local.Tensor_CRK_Face_Corrections[0] * (1. + Bi_dot_dx) * dwk_ij * (+kernel.dp[k])
                                    + (local.Tensor_CRK_Face_Corrections[4+k] + dAi_etc_dot_dx[k]) * wk_ij);
            double Aj = -V_i*V_j * (  CPj.Tensor_CRK_Face_Corrections[0] * (1. + Bj_dot_dx) * dwk_ij * (-kernel.dp[k])
                                    + (CPj.Tensor_CRK_Face_Corrections[4+k] + dAj_etc_dot_dx[k]) * wk_ij);
            Face_Area_Vec[k] = (Ai - Aj) * All.cf_atime * All.cf_atime;
            Face_Area_Norm += Face_Area_Vec[k] * Face_Area_Vec[k];
            facenormal_dot_dp += Face_Area_Vec[k] * kernel.dp[k];
        }
    }
#endif

#ifdef EOS_ELASTIC
    {
        /* elastic solids: as the gradient matrix of either cell becomes ill-conditioned, blend the face smoothly toward the
           kernel-gradient face; one weight per pair keeps the face antisymmetric, so the pair exchange stays conserving */
        double condition_number_max = DMAX(fabs((double)local.ConditionNumber), fabs((double)CPj.ConditionNumber));
        double s = DMIN(1., DMAX(0., (condition_number_max - CONDITION_NUMBER_FACE_BLEND_START) / (CONDITION_NUMBER_FACE_BLEND_FULL - CONDITION_NUMBER_FACE_BLEND_START)));
        double w = s * s * (3. - 2. * s);
#ifdef EOS_TYPES_DEFAULTGAS_AND_SOLIDS
        if(!solid_material_is_elastic(local.CompositionType) && !solid_material_is_elastic(CPj.CompositionType)) {w = 0;} /* gas pairs of a gas + solid build keep the matrix face */
#endif
        if(w > 0) {
            Face_Area_Vec = (1. - w) * Face_Area_Vec + w * (kernel.dp * kernel_gradient_face_area(kernel, wt_i, wt_j, V_i, V_j));
            Face_Area_Norm = Face_Area_Vec.norm_sq();
            facenormal_dot_dp = dot(Face_Area_Vec, kernel.dp);
        }
    }
#endif

    /* ill-conditioned gradient matrix: fall back to RSPH EOM for stability */
    if((CPj.ConditionNumber * CPj.ConditionNumber > 1.0e12 + cnumcrit2) || (facenormal_dot_dp < 0)) {
        double face_kernel = kernel_gradient_face_area(kernel, wt_i, wt_j, V_i, V_j);
        Face_Area_Vec  = kernel.dp * face_kernel;
        Face_Area_Norm = face_kernel * face_kernel * r2;
    }

    Face_Area_Norm = sqrt(Face_Area_Norm);

#if defined(HYDRO_FACE_VOLUME_RECONSTRUCTION_CORRECTION)
    {
        double Vi_phys = V_i / All.cf_a3inv;
        double Vj_phys = V_j / All.cf_a3inv;
        double Vol_min = fabs(0.5 * facenormal_dot_dp) * All.cf_atime / 3.;
        if(Vol_min > DMIN(Vi_phys, Vj_phys)) {
            if(Vol_min > Vi_phys) { Vi_inv_corr = Vi_phys / Vol_min; }
            if(Vol_min > Vj_phys) { Vj_inv_corr = Vj_phys / Vol_min; }
        }
    }
#endif

#if (SLOPE_LIMITER_TOLERANCE == 0) || (defined(GENERAL_RELATIVITY) && (HYDRO_FIX_MESH_MOTION >= 5)) /* GR: always on for moving meshes, as in the C/C++ GR code */
    {
        double Amax = DMIN(Get_Particle_Expected_Area(Particle_Size_i),
                           Get_Particle_Expected_Area(Particle_Size_j));
        if(Face_Area_Norm > Amax) {
            Face_Area_Vec *= (Amax / Face_Area_Norm);
            Face_Area_Norm = Amax;
        }
    }
#endif
#endif /* HYDRO_MESHLESS_FINITE_MASS || HYDRO_MESHLESS_FINITE_VOLUME */
}

#endif /* COMPUTE_FINITEVOL_FACES_FUNCTIONS_H */
