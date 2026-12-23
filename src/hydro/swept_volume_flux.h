#ifndef HYDRO_SWEPT_VOLUME_FLUX_CORE_H
#define HYDRO_SWEPT_VOLUME_FLUX_CORE_H

#include <math.h>

#ifndef KOKKOS_INLINE_FUNCTION
#if defined(GIZMO_GPU_COMPILER)
#define KOKKOS_INLINE_FUNCTION __host__ __device__ inline
#else
#define KOKKOS_INLINE_FUNCTION inline
#endif
#endif

struct hydro_swept_volume_pair_in {
    double Face_Area_Norm;
    double face_area_dot_vel;
    double face_vel_i;
    double face_vel_j;
    double riemann_P_M;
    double riemann_S_M;
    double kernel_vsig;
    double cf_atime;
    double cf_a3inv;
    double dt_hydrostep_i;
    double dt_hydrostep_j;
    double V_i;
    double V_j;
    double Volume_Target_i;
    double Volume_Target_j;
    double dgcl_reg_alpha;
    bool include_mfm_sm;
};

struct hydro_swept_volume_pair_out {
    double dt_volume_rate_i;
    double dvolume_i;
    double dvolume_j_crossbin;
};

/* Pairwise-antisymmetric Discrete Geometric Conservation Law (DGCL) swept-volume
 * flux across meshless face (i, j).
 *
 * Sign and cosmological unit conventions:
 *   - Face_Area_Vec = Face_Area_Norm * n_unit points j -> i (along dp = x_i - x_j) in
 *     physical area units (scaled by cf_atime^2 in compute_finitevol_faces), so the
 *     outward area vector from cell i toward cell j is -Face_Area_Vec.
 *   - face_area_dot_vel = dot(v_frame, n_unit) / cf_atime is physical velocity.
 *   - riemann_S_M (reimann.h:168) and kernel_vsig (timestep.cc:103) are already in
 *     physical velocity units and must not be divided by cf_atime again.
 *   - dt_volume_rate_i is physical volume rate (L_phys^3 / T_phys); multiplying by
 *     dt_hydrostep_i * cf_a3inv converts to comoving volume increment (L_com^3),
 *     matching Volume_ExplicitInt = Mass / Density.
 *   - No single-sided +Face_Area_Norm * face_vel_i / -Face_Area_Norm * face_vel_j
 *     terms are added: under exact closure sum_j A_ij . v_i == 0 identically, while
 *     when shock/contact face or centroid guards fire (sum_j A_ij != 0), strict
 *     pairwise antisymmetry guarantees dV_ij + dV_ji == 0 on every pair (both
 *     same-bin and cross-bin) so total volume sum_i V_i is conserved to round-off. */
KOKKOS_INLINE_FUNCTION
hydro_swept_volume_pair_out hydro_compute_swept_volume_pair(const hydro_swept_volume_pair_in &in)
{
    (void)in.face_vel_i;
    (void)in.face_vel_j;
    (void)in.cf_atime;
    double v_pair_flux = -in.Face_Area_Norm * in.face_area_dot_vel;
    if(in.include_mfm_sm) {
        if((in.riemann_P_M > 0.0) && !isnan(in.riemann_P_M) && isfinite(in.riemann_S_M)) {
            v_pair_flux -= in.Face_Area_Norm * in.riemann_S_M;
        }
    }
    if(in.dgcl_reg_alpha > 0.0) {
        const double V1_i = (in.Volume_Target_i > 0.0) ? in.Volume_Target_i : in.V_i;
        const double V1_j = (in.Volume_Target_j > 0.0) ? in.Volume_Target_j : in.V_j;
        const double denom_v = V1_i + V1_j;
        if(denom_v > 0.0) {
            const double vsig_phys = 0.5 * in.kernel_vsig;
            const double dv_err = (V1_i - in.V_i) - (V1_j - in.V_j);
            v_pair_flux += in.dgcl_reg_alpha * in.Face_Area_Norm * vsig_phys * (dv_err / denom_v);
        }
    }
    hydro_swept_volume_pair_out out = {v_pair_flux, 0.0, 0.0};
    const double dt_fac_vol = in.dt_hydrostep_i * in.cf_a3inv;
    if(in.dt_hydrostep_i <= in.dt_hydrostep_j) {
        out.dvolume_i = v_pair_flux * dt_fac_vol;
    }
    if(in.dt_hydrostep_i < in.dt_hydrostep_j) {
        out.dvolume_j_crossbin = -v_pair_flux * dt_fac_vol;
    }
    return out;
}

#endif /* HYDRO_SWEPT_VOLUME_FLUX_CORE_H */

#undef HYDRO_SWEPT_VOLUME_INCLUDE_MFM_SM
#if defined(HYDRO_MESHLESS_FINITE_MASS) && !defined(HYDRO_MFM_NO_SM_SWEPT_VOL)
#define HYDRO_SWEPT_VOLUME_INCLUDE_MFM_SM true
#else
#define HYDRO_SWEPT_VOLUME_INCLUDE_MFM_SM false
#endif
