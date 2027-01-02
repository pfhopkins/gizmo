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
    double dt_sync; /* HYDRO_TIMEBIN_CONSISTENT_EXCHANGE: half of (this face's step now - the step its last opening half-kick was booked with); 0 otherwise */
};

struct hydro_swept_volume_pair_out {
    double dt_volume_rate_i;
    double dvolume_i;
    double dvolume_j_crossbin;
    double dvolume_sync_i;
    double dvolume_sync_j_crossbin;
};

/* HYDRO_TIMEBIN_CONSISTENT_EXCHANGE. A face is evaluated whenever the shorter-stepped of its two cells ends a step, and books flux * (that step): half
 * closes the face's step that just ended, half opens its next one. The opening half is therefore booked with the step before the timesteps are
 * reassigned. This returns half the difference between the step the face just completed and the one its opening half was booked with, in integer
 * time: flux * this completes that opening half-kick (with the flux of now, a second-order difference). Zero whenever the step did not change. */
template <typename TI>
KOKKOS_INLINE_FUNCTION
double hydro_timebin_face_sync_halfstep(TI ti_current, TI beg_i, TI step_i, TI prev_i, TI beg_j, TI step_j, TI prev_j)
{
    const TI d_new = (step_i < step_j) ? step_i : step_j;
    const TI beg   = (beg_i > beg_j) ? beg_i : beg_j;   /* the start of the face's step: that of the cell whose step began last */
    if(d_new <= 0 || beg + d_new != ti_current) {return 0.0;} /* not on the regular nested schedule (first evaluation, a woken cell) */
    const TI D_i = (beg_i == beg && prev_i > 0) ? prev_i : step_i; /* the step each cell was on when the face was last evaluated */
    const TI D_j = (beg_j == beg && prev_j > 0) ? prev_j : step_j;
    const TI d_old = (D_i < D_j) ? D_i : D_j;
    return 0.5 * ((double)d_new - (double)d_old);
}

/* The existing per-face donor budget, shared by ordinary and timestep-completion exchange. */
KOKKOS_INLINE_FUNCTION
double hydro_pair_mass_limit(double donor_mass) {return 0.1 * donor_mass;}

KOKKOS_INLINE_FUNCTION
double hydro_timebin_sync_mass(double mass_flux, double dt_sync, double ordinary_mass, double mass_i, double mass_j)
{
    double dm = mass_flux * dt_sync;
    if(dm == 0.0) {return 0.0;}
    double limit = hydro_pair_mass_limit((dm > 0.0) ? mass_j : mass_i);
    if(dm * ordinary_mass > 0.0) {limit = (limit > fabs(ordinary_mass)) ? limit - fabs(ordinary_mass) : 0.0;}
    if(fabs(dm) > limit) {dm *= limit / fabs(dm);}
    return dm;
}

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
    hydro_swept_volume_pair_out out = {v_pair_flux, 0.0, 0.0, 0.0, 0.0};
    const double dt_fac_vol = in.dt_hydrostep_i * in.cf_a3inv;
    if(in.dt_hydrostep_i <= in.dt_hydrostep_j) {
        out.dvolume_i = v_pair_flux * dt_fac_vol;
    }
    if(in.dt_hydrostep_i < in.dt_hydrostep_j) {
        out.dvolume_j_crossbin = -v_pair_flux * dt_fac_vol;
    }
    if(in.dt_sync != 0.0) { /* booked by the same side as the exchange itself */
        if(in.dt_hydrostep_i <= in.dt_hydrostep_j) {out.dvolume_sync_i = v_pair_flux * in.dt_sync * in.cf_a3inv;}
        if(in.dt_hydrostep_i < in.dt_hydrostep_j) {out.dvolume_sync_j_crossbin = -v_pair_flux * in.dt_sync * in.cf_a3inv;}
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
