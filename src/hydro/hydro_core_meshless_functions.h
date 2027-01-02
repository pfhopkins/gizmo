/* hydro_core_meshless_functions.h -- MFM / MFV Riemann core, as a function.
 *
 * Replaces the #include-fragment hydro/hydro_core_meshless.h that carried the
 * full face reconstruction + Riemann solve + flux projection for the meshless
 * methods. The original fragment relied on about two dozen enclosing-scope
 * variables; here those become explicit arguments (with references for the
 * ones that are mutated: face_vel_i/j, Face_Area_Vec, Face_Area_Norm,
 * face_area_dot_vel, kernel.vsig via MFM+GALSF, Fluxes, Riemann_vec,
 * Riemann_out, mdot_estimated, out.MaxShockMachNumber).
 *
 * Body compiles to nothing under HYDRO_SPH — hydro_core_sph has its own
 * function (hydro_core_sph_functions.h).
 *
 * Requires allvars.h, kernel.h, hydro_structs.h, reimann.h, hydro_pair_types.h,
 * compute_finitevol_faces_functions.h included.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#ifndef HYDRO_CORE_MESHLESS_FUNCTIONS_H
#define HYDRO_CORE_MESHLESS_FUNCTIONS_H

#include "hydro_pair_types.h"
#include "compute_finitevol_faces_functions.h"
#ifdef CBE_INTEGRATOR_ON_GAS_MESH
#include "../sidm/cbe_integrator_flux_functions.h"
#endif

#ifdef GENERAL_RELATIVITY
/* GR quantities of the neighbour j that the pair body derives once and the meshless core consumes */
struct hydro_gr_pair_j
{
    Vec3<double> VelCoord_j;      /*!< coordinate velocity dx/dt of the mesh-generating point of j */
    Vec3<double> FourVelocity_j;  /*!< W*v of j (Eulerian velocity, limited where required) */
    int gr_limiter_j;             /*!< Lorentz-factor limiter flag of j (used for the whole pair, as in the C/C++ GR code) */
};
#endif

#ifdef MHD_MODIFIED_GRADIENT
/* Set the face-normal B of both Riemann input states to one value (lab frame, n_unit along the face). */
KOKKOS_INLINE_FUNCTION
void mg_set_common_face_normal(struct Input_vec_Riemann &Riemann_vec, const Vec3<double> &n_unit, double Bn)
{
    double Bn_R = 0, Bn_L = 0;
    for(int k=0; k<3; k++) {Bn_R += Riemann_vec.R.B[k] * n_unit[k]; Bn_L += Riemann_vec.L.B[k] * n_unit[k];}
    for(int k=0; k<3; k++) {Riemann_vec.R.B[k] += (Bn - Bn_R) * n_unit[k]; Riemann_vec.L.B[k] += (Bn - Bn_L) * n_unit[k];}
}
#endif


template <bool IsSubstep = false>
KOKKOS_INLINE_FUNCTION
void hydro_core_meshless_compute_pair(
    const struct hydro_data_in &local,
    int j,
    struct particle_data *P,
    struct gas_cell_data *CellP,
    const Vec3<MyDouble> &VelPred_j,
    const Vec3<MyDouble> &ParticleVel_j,
    const Vec3<double> &BPred_j,
    double PhiPred_j,
#ifdef GENERAL_RELATIVITY
    const struct hydro_gr_pair_j &grj,
#endif
    struct kernel_hydra &kernel,
    double rinv, double r2,
    double V_i, double V_j,
    double Particle_Size_i, double Particle_Size_j,
    double cnumcrit2,
    double fac_magnetic_pressure,
    double tensile_correction_factor,
    double epsilon_entropic_eos_big,
    double epsilon_entropic_eos_small,
    const double *CosmicRayPressure_j,
    Vec3<double> &Face_Area_Vec,
    double &Face_Area_Norm,
    double &face_vel_i,
    double &face_vel_j,
    double &face_area_dot_vel,
    double &mdot_estimated,
    Vec3<double> &face_velocity_jump,
    struct Input_vec_Riemann &Riemann_vec,
    struct Riemann_outputs &Riemann_out,
    struct Conserved_var_Riemann &Fluxes,
    struct hydro_data_out &out,
    int substep_mode,
    int *TimeBinActive_arr,
    int *NeedToWakeup_flag,
    const WakeupDirtyDeviceView &WakeupDirty_view,
    struct particle_data *P_write = nullptr,
    const struct transport_substep_pair_geom *cooling_face_in = nullptr)
{
#ifndef HYDRO_SPH
    int k;
    double s_star_ij, s_i, s_j, dummy_pressure;
    double distance_from_i[3], distance_from_j[3];
    double leak_vs_tol = 0;
    Vec3<double> v_frame;
#if !(defined(HYDRO_KERNEL_SURFACE_VOLCORR) || defined(EOS_ELASTIC))
    leak_vs_tol = 0.5 * (local.FaceClosureError + CellP[j].FaceClosureError);
#endif
    dummy_pressure = 0;
    face_area_dot_vel = 0; face_vel_i = 0; face_vel_j = 0; Face_Area_Norm = 0;

    double Pressure_i = local.Pressure, Pressure_j = CellP[j].Pressure;
#if defined(EOS_TILLOTSON) || defined(EOS_ELASTIC) || defined(EOS_ANEOS)
    if((Pressure_i < 0) || (Pressure_j < 0)) {
        dummy_pressure = -DMIN(Pressure_i, Pressure_j);
        Pressure_i += dummy_pressure; Pressure_j += dummy_pressure;
#ifdef EOS_ELASTIC
        /* the correction guards elastic tension against pairing; in material that has recently flowed plastically it is not
           needed and its repulsion feeds a tensile runaway, so it switches off smoothly as the pair's larger recent-yield memory
           rises from TENSILE_CORRECTION_YIELD_MEMORY_ONSET to twice that */
        double yield_memory = DMAX(local.RecentYieldMemory, CellP[j].RecentYieldMemory);
        if(yield_memory > TENSILE_CORRECTION_YIELD_MEMORY_ONSET)
        {
            double s = DMIN(1., (yield_memory - TENSILE_CORRECTION_YIELD_MEMORY_ONSET) / TENSILE_CORRECTION_YIELD_MEMORY_ONSET);
            tensile_correction_factor *= 1. - s * s * (3. - 2. * s);
        }
#endif
        dummy_pressure *= 1. - tensile_correction_factor;
    }
#endif
#ifdef COSMIC_RAY_FLUID
    for(k=0; k<N_CR_PARTICLE_BINS; k++) {
        Fluxes.CosmicRayPressure[k] = 0;
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
        Fluxes.CosmicRayAlfvenEnergy[k][0] = Fluxes.CosmicRayAlfvenEnergy[k][1] = 0;
#endif
    }
#endif

    V_j = P[j].Mass / CellP[j].Density;
    s_star_ij = 0;

    double Vi_inv_corr = 1.0, Vj_inv_corr = 1.0;
#ifdef HYDRO_PAIR_SUBSTEP_COOLING_CACHED_FACE
    volatile int face_from_cooling_cache = 0; /* volatile: a runtime gate in device code */
#else
    const int face_from_cooling_cache = 0; /* no cached faces in this build */
#endif
#ifdef HYDRO_PAIR_SUBSTEP_COOLING_CACHED_FACE
    if constexpr (IsSubstep) {
        if(cooling_face_in != nullptr) {
            if(!(cooling_face_in->Face_Area_Norm > 0.0)) {
                memset(&Fluxes, 0, sizeof(struct Conserved_var_Riemann));
#ifdef DIVBCLEANING_DEDNER
                Riemann_out.phi_normal_mean = Riemann_out.phi_normal_db = 0;
#endif
                return;
            }
            Face_Area_Vec[0] = cooling_face_in->Face_Area_Vec[0];
            Face_Area_Vec[1] = cooling_face_in->Face_Area_Vec[1];
            Face_Area_Vec[2] = cooling_face_in->Face_Area_Vec[2];
            Face_Area_Norm   = cooling_face_in->Face_Area_Norm;
            face_from_cooling_cache = 1;
        } else {
            compute_finitevol_faces(local, CellP[j], kernel, rinv, r2, V_i, V_j,
                                    Particle_Size_i, Particle_Size_j, cnumcrit2,
                                    Face_Area_Vec, Face_Area_Norm, Vi_inv_corr, Vj_inv_corr);
        }
    } else
#endif
    {
        (void)cooling_face_in;
        compute_finitevol_faces(local, CellP[j], kernel, rinv, r2, V_i, V_j,
                                Particle_Size_i, Particle_Size_j, cnumcrit2,
                                Face_Area_Vec, Face_Area_Norm, Vi_inv_corr, Vj_inv_corr);
    }
    (void)face_from_cooling_cache;
#ifdef HYDRO_EXACT_FACE_CLOSURE
    if(!face_from_cooling_cache && Face_Area_Norm > 0) {
        const Vec3<double> A_orig = Face_Area_Vec;
        const double A_norm_orig = Face_Area_Norm;
        Vec3<double> dphi = {};
        dphi[0] = (double)local.FaceClosurePhi[0] - (double)CellP[j].FaceClosurePhi[0];
        dphi[1] = (double)local.FaceClosurePhi[1] - (double)CellP[j].FaceClosurePhi[1];
        dphi[2] = (double)local.FaceClosurePhi[2] - (double)CellP[j].FaceClosurePhi[2];
        Face_Area_Vec -= Face_Area_Norm * dphi;
#ifdef HYDRO_DUAL_MOMENT_CLOSURE
        {
            const Vec3<double> A_closed = Face_Area_Vec;
            for(int ka = 0; ka < 3; ka++) {
                const double g0 = 0.5 * ((double)local.FaceClosureG[ka][0] + (double)CellP[j].FaceClosureG[ka][0]);
                const double g1 = 0.5 * ((double)local.FaceClosureG[ka][1] + (double)CellP[j].FaceClosureG[ka][1]);
                const double g2 = 0.5 * ((double)local.FaceClosureG[ka][2] + (double)CellP[j].FaceClosureG[ka][2]);
                Face_Area_Vec[ka] = g0 * A_closed[0] + g1 * A_closed[1] + g2 * A_closed[2];
            }
        }
#endif
        /* Pairwise-symmetric orientation & magnitude guard across severe shock/contact jumps:
         * never allow Hodge projection to flip a face's orientation (A_new . A_orig <= 0) or
         * amplify a tiny outer-kernel pair by > 2.5x across a 10^3 density jump! Because A_ji = -A_ij,
         * both A_new . A_orig and |A_new| / |A_orig| are 100% symmetric between (i,j) and (j,i),
         * preserving exact pairwise conservation while staying 100% inactive on smooth flows! */
        double A_new_norm = sqrt(Face_Area_Vec.norm_sq());
        const double dot_orig = Face_Area_Vec[0] * A_orig[0] + Face_Area_Vec[1] * A_orig[1] + Face_Area_Vec[2] * A_orig[2];
        if(dot_orig <= 0.1 * A_norm_orig * A_new_norm) {
            Face_Area_Vec = 0.1 * A_orig;
            A_new_norm = 0.1 * A_norm_orig;
        } else if(A_new_norm > 2.5 * A_norm_orig) {
            const double sc_a = (2.5 * A_norm_orig) / A_new_norm;
            Face_Area_Vec *= sc_a;
            A_new_norm = 2.5 * A_norm_orig;
        }
        Face_Area_Norm = A_new_norm;
    }
#endif

    if(Face_Area_Norm == 0) {
        memset(&Fluxes, 0, sizeof(struct Conserved_var_Riemann));
#ifdef DIVBCLEANING_DEDNER
        Riemann_out.phi_normal_mean = Riemann_out.phi_normal_db = 0;
#endif
        return;
    }

    if((Face_Area_Norm <= 0) || (isnan(Face_Area_Norm))) {
        PRINT_WARNING("PANIC! Face_Area_Norm=%g Mij=%g/%g wk_ij=%g/%g Vij=%g/%g dx/dy/dz=%g/%g/%g NVT=%g/%g/%g NVT_j=%g/%g/%g \n",
            Face_Area_Norm, local.Mass, P[j].Mass, kernel.wk_i, kernel.wk_j, V_i, V_j,
            kernel.dp[0], kernel.dp[1], kernel.dp[2],
            local.NV_T[0][0], local.NV_T[0][1], local.NV_T[0][2],
            CellP[j].NV_T[0][0], CellP[j].NV_T[0][1], CellP[j].NV_T[0][2]);
    }
    Vec3<double> n_unit = Face_Area_Vec / Face_Area_Norm;

#ifdef HYDRO_DUAL_MOMENT_CLOSURE
    {
        /* Exact 1st-order divergence-consistent shared face centroid:
         * c_ij = 0.5*(x_i + x_j) + dc_ij, where dc_ij[b] = r^2 * sum_a A_ij[a] * (Lambda_i[a][b] - Lambda_j[a][b]).
         * Because A_ji = -A_ij and (Lambda_j - Lambda_i) = -(Lambda_i - Lambda_j), dc_ji == +dc_ij identically,
         * so both cells i and j reconstruct to the EXACT SAME shared face centroid c_ij (100% conservative)! */
        double dc_ij[3] = {0.0, 0.0, 0.0};
        for(int kb = 0; kb < 3; kb++) {
            double dlam_dot_A = 0.0;
            for(int ka = 0; ka < 3; ka++) {
                dlam_dot_A += ((double)local.FaceClosureLambda[ka][kb] - (double)CellP[j].FaceClosureLambda[ka][kb]) * Face_Area_Vec[ka];
            }
            dc_ij[kb] = r2 * dlam_dot_A;
        }
        const double dc_norm = sqrt(dc_ij[0] * dc_ij[0] + dc_ij[1] * dc_ij[1] + dc_ij[2] * dc_ij[2]);
        const double v_lo = DMIN(V_i, V_j), v_hi = DMAX(V_i, V_j);
        /* Across severe >4x cell-volume jumps (e.g. 10^3 LeBlanc contact), smoothly taper shared
         * centroid shift toward the geometric midpoint so dc_ij never overshoots the smaller cell! */
        const double vol_taper = (v_hi > 2.0 * v_lo && v_hi > 0.0) ? DMIN(1.0, (2.0 * v_lo) / v_hi) : 1.0;
        dc_ij[0] *= vol_taper; dc_ij[1] *= vol_taper; dc_ij[2] *= vol_taper;
        const double dc_cap = 0.48 * kernel.r * vol_taper;
        if(dc_norm * vol_taper > dc_cap && dc_norm > 0.0) {
            const double sc_dc = dc_cap / (dc_norm * vol_taper);
            dc_ij[0] *= sc_dc; dc_ij[1] *= sc_dc; dc_ij[2] *= sc_dc;
        }
        for(k = 0; k < 3; k++) {
            distance_from_i[k] = -0.5 * kernel.dp[k] + dc_ij[k];
            distance_from_j[k] =  0.5 * kernel.dp[k] + dc_ij[k];
        }
        const double s_proj = (dc_ij[0] * kernel.dp[0] + dc_ij[1] * kernel.dp[1] + dc_ij[2] * kernel.dp[2]) * rinv;
        s_star_ij = s_proj;
        s_i = s_proj - 0.5 * kernel.r;
        s_j = s_proj + 0.5 * kernel.r;
#if defined(HYDRO_MESHLESS_FINITE_VOLUME)
        v_frame = 0.5 * (local.ParticleVel + ParticleVel_j);
        /* In MFV, mesh-generating velocity ParticleVel differs from fluid velocity Vel (e.g. GlassAcc relaxation or fixed mesh);
         * ONLY extrapolate v_frame along dc_ij when ParticleVel == Vel (pure Lagrangian mesh motion) AND within the convex hull
         * of (ParticleVel_i, ParticleVel_j) + local sound speed so supersonic velocity gradients across shocks never inject a
         * super-fast artificial face velocity! */
        const double dv_mesh_i = (local.ParticleVel - local.Vel).norm_sq();
        const double dv_mesh_j = (ParticleVel_j - VelPred_j).norm_sq();
        const double cs_pair = 0.5 * ((double)kernel.sound_i + (double)kernel.sound_j);
        if(dv_mesh_i <= 1e-6 * cs_pair * cs_pair && dv_mesh_j <= 1e-6 * cs_pair * cs_pair) {
            for(k = 0; k < 3; k++) {
                double dv_f = 0.0;
                for(int kd = 0; kd < 3; kd++) {
                    dv_f += 0.5 * ((double)local.Gradients.Velocity[k][kd] + (double)CellP[j].Gradients.Velocity[k][kd]) * dc_ij[kd];
                }
                const double dv_cap = 0.5 * fabs((double)local.ParticleVel[k] - (double)ParticleVel_j[k]) + 0.25 * cs_pair;
                if(dv_f >  dv_cap) dv_f =  dv_cap;
                if(dv_f < -dv_cap) dv_f = -dv_cap;
                v_frame[k] += dv_f;
            }
        }
#else
        v_frame = 0.5 * (local.Vel + VelPred_j);
        {
            const double cs_pair = 0.5 * ((double)kernel.sound_i + (double)kernel.sound_j);
            for(k = 0; k < 3; k++) {
                double dv_f = 0.0;
                for(int kd = 0; kd < 3; kd++) {
                    dv_f += 0.5 * ((double)local.Gradients.Velocity[k][kd] + (double)CellP[j].Gradients.Velocity[k][kd]) * dc_ij[kd];
                }
                const double dv_cap = 0.5 * fabs((double)local.Vel[k] - (double)VelPred_j[k]) + 0.25 * cs_pair;
                if(dv_f >  dv_cap) dv_f =  dv_cap;
                if(dv_f < -dv_cap) dv_f = -dv_cap;
                v_frame[k] += dv_f;
            }
        }
#endif
    }
    double dc_perp[3] = {0.0, 0.0, 0.0};
#else
    s_i =  0.5 * kernel.r;
    s_j = -0.5 * kernel.r;
#ifdef HYDRO_SHIFTED_FACE_CENTROID
    {
        const double Ri_code = Particle_Size_i / All.cf_atime;
        const double Rj_code = Particle_Size_j / All.cf_atime;
        double s_rad = 0.5 * (Rj_code * Rj_code - Ri_code * Ri_code) * rinv;
        const double s_cap = 0.20 * kernel.r;
        if(s_rad >  s_cap) s_rad =  s_cap;
        if(s_rad < -s_cap) s_rad = -s_cap;
        s_star_ij = s_rad;
    }
#endif
    s_i = s_star_ij - s_i;
    s_j = s_star_ij - s_j;
    distance_from_i[0] = kernel.dp[0] * rinv;
    distance_from_i[1] = kernel.dp[1] * rinv;
    distance_from_i[2] = kernel.dp[2] * rinv;
    for(k=0; k<3; k++) { distance_from_j[k] = distance_from_i[k] * s_j; distance_from_i[k] *= s_i; }
    v_frame = rinv * (-s_i * VelPred_j + s_j * local.Vel);
#if defined(HYDRO_MESHLESS_FINITE_VOLUME)
    v_frame = rinv * (-s_i * ParticleVel_j + s_j * local.ParticleVel);
#endif
    double dc_perp[3] = {0.0, 0.0, 0.0};
#if defined(HYDRO_SHIFTED_FACE_CENTROID) && (NUMDIMS > 1)
    {
        const double h_j_sc = (double)P[j].KernelRadius;
        double h_j_nd = h_j_sc;
        for(int kd = 1; kd < NUMDIMS; kd++) h_j_nd *= h_j_sc;
        const double V0_j_sc = VOLUME_NORM_COEFF_FOR_NDIMS * h_j_nd / DMAX((double)P[j].NumNgb, 1.0);
        const double dfac_j = 1.0 / (double)(NUMDIMS - 1);
        const double dc_avg0 = 0.5 * ((double)local.CavityOffset[0] + V0_j_sc * dfac_j * (double)CellP[j].NV_T_face_weights[0]);
        const double dc_avg1 = 0.5 * ((double)local.CavityOffset[1] + V0_j_sc * dfac_j * (double)CellP[j].NV_T_face_weights[1]);
        const double dc_avg2 = 0.5 * ((double)local.CavityOffset[2] + V0_j_sc * dfac_j * (double)CellP[j].NV_T_face_weights[2]);
        const double rh0 = kernel.dp[0] * rinv, rh1 = kernel.dp[1] * rinv, rh2 = kernel.dp[2] * rinv;
        const double proj_dc = dc_avg0 * rh0 + dc_avg1 * rh1 + dc_avg2 * rh2;
        dc_perp[0] = dc_avg0 - proj_dc * rh0;
        dc_perp[1] = dc_avg1 - proj_dc * rh1;
        dc_perp[2] = dc_avg2 - proj_dc * rh2;
        const double dcp_norm = sqrt(dc_perp[0] * dc_perp[0] + dc_perp[1] * dc_perp[1] + dc_perp[2] * dc_perp[2]);
        const double dcp_cap = 0.30 * kernel.r;
        if(dcp_norm > dcp_cap && dcp_norm > 0.0) {
            const double sc_dc = dcp_cap / dcp_norm;
            dc_perp[0] *= sc_dc; dc_perp[1] *= sc_dc; dc_perp[2] *= sc_dc;
        }
    }
#endif
#endif

#ifdef CBE_INTEGRATOR_ON_GAS_MESH
    if(substep_mode == HYDRO_PAIR_HYDRO_PASS && Face_Area_Norm > 0) {
        double Q_i[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS];
        double Q_j[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS];
        cbe_build_flux_frame_Q_from_canonical_moments(local.CBE_basis_moments_pred, V_i,
                                                       All.cf_a3inv, All.cf_atime, Q_i);
        cbe_build_flux_frame_Q_from_canonical_moments(CellP[j].CBE_basis_moments_pred, V_j,
                                                       All.cf_a3inv, All.cf_atime, Q_j);

        CbeFaceGeometry face = {};
        face.Face_Area_Norm = Face_Area_Norm;
        face.h_i = kernel.h_i;
        face.h_j = kernel.h_j;
        face.V_i = V_i;
        face.V_j = V_j;
        face.psi_i = face.psi_j = 0.5;
        face.motion_policy = CBE_FACE_VEL_PRESCRIBED;
#if defined(CBE_INTEGRATOR_DUST) && defined(CBE_INTEGRATOR_COLLISIONS)
        const double grain_size_i = (local.CBE_GrainSize > 0) ? local.CBE_GrainSize : All.Grain_Size_Min;
        const double grain_size_j = (P[j].Grain_Size > 0) ? P[j].Grain_Size : All.Grain_Size_Min;
        face.collision_sigma_over_mass = 0.5 *
            (grain_cross_section_per_unit_mass(grain_size_i, All.CBEGrainCrossSectionRenorm) +
             grain_cross_section_per_unit_mass(grain_size_j, All.CBEGrainCrossSectionRenorm));
#elif defined(CBE_INTEGRATOR_COLLISIONS)
        face.collision_sigma_over_mass = All.CBECollisionCrossSection;
#else
        face.collision_sigma_over_mass = 0;
#endif
        for(int kd = 0; kd < 3; kd++) {
            face.Face_Area_Vec[kd] = -Face_Area_Vec[kd];
            face.A_hat[kd] = face.Face_Area_Vec[kd] / Face_Area_Norm;
            face.dp[kd] = kernel.dp[kd];
#ifdef FREEZE_HYDRO
            face.v_face_phys[kd] = 0;
#else
            face.v_face_phys[kd] = v_frame[kd] / All.cf_atime;
#endif
        }

        CbeFaceReconstruction recon = {};
#ifdef CBE_INTEGRATOR_WITHGRADIENTS
        recon.grad_i = local.Gradients_CBE_basis_moments;
        recon.grad_j = CellP[j].Gradients_CBE_basis_moments;
        for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++) {
            for(int kd = 0; kd < 3; kd++) {
                recon.prev_rho_grad_i[kb][kd] = local.Gradients_CBE_prev_rho[kb][kd];
                recon.prev_rho_grad_j[kb][kd] = CellP[j].Gradients_CBE_prev_rho[kb][kd];
            }
        }
#endif

        double physical_dt[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS] = {};
        double face_out_mass_dt[CBE_INTEGRATOR_NBASIS] = {};
        CbeFaceFluxOut cbe_out = {};
        cbe_out.moments_dt = physical_dt;
        cbe_out.out_mass_dt = face_out_mass_dt;
        cbe_out.max_vsig = &out.CBE_MaxSignalVel;
        const double neighbor_max_vsig = DMAX(CellP[j].CBE_MaxSignalVel,
                                               CellP[j].MaxSignalVel);
        cbe_out.neighbor_max_vsig = &neighbor_max_vsig;
        cbe_out.neighbor_is_active = TimeBinActive_arr ? TimeBinActive_arr[P[j].TimeBin] : 1;
        cbe_evaluate_face_core(Q_i, Q_j, recon, face, cbe_out);

        const double a = All.cf_atime;
        for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++) {
            out.CBE_basis_out_mass_dt[kb] += face_out_mass_dt[kb];
            out.CBE_basis_moments_dt[kb][0] += physical_dt[kb][0];
#ifdef CBE_INTEGRATOR_DUST
            const double mass_out = DMAX(0.0,face_out_mass_dt[kb]);
            const double mass_in = DMAX(0.0,physical_dt[kb][0]+mass_out);
            const double size_in = (P[j].Grain_Size > 0) ? P[j].Grain_Size : All.Grain_Size_Min;
            const double size_out = (local.CBE_GrainSize > 0) ? local.CBE_GrainSize : All.Grain_Size_Min;
            out.CBE_GrainNumber_dt += mass_in/(size_in*size_in*size_in)
                                           - mass_out/(size_out*size_out*size_out);
#ifdef GRAIN_EVOLUTION
            for(int gs=0;gs<GRAIN_NUM_SPECIES;gs++) {
                out.CBE_DustSpeciesMass_dt[gs] += mass_in*P[j].Composition[gs]
                                                   - mass_out*local.CBE_DustComposition[gs];
            }
#endif
#endif
            for(int kd = 0; kd < NUMDIMS; kd++)
                cbe_basis_p_a(out.CBE_basis_moments_dt[kb], kd,
                              a * cbe_basis_p_r(physical_dt[kb], kd));
#ifdef CBE_INTEGRATOR_SECONDMOMENT
            for(int ka = 0; ka < NUMDIMS; ka++)
                for(int kb2 = ka; kb2 < NUMDIMS; kb2++)
                    cbe_basis_T_w(out.CBE_basis_moments_dt[kb], ka, kb2,
                                  cbe_basis_T_r(out.CBE_basis_moments_dt[kb], ka, kb2)
                                  + a * a * cbe_basis_T_r(physical_dt[kb], ka, kb2));
#endif
#ifdef CBE_INTEGRATOR_HEATFLUX
            for(int kd = 0; kd < NUMDIMS; kd++)
                cbe_basis_q_w(out.CBE_basis_moments_dt[kb], kd,
                              cbe_basis_q_r(out.CBE_basis_moments_dt[kb], kd)
                              + a * a * a * cbe_basis_q_r(physical_dt[kb], kd));
#endif
        }
        if(cbe_out.set_wakeup_j) {
            const int wakeup_val = wakeup_flag_from_timebin(local.TimeBin);
            struct particle_data *P_wakeup = (P_write != nullptr) ? P_write : P;
            HYDRO_ATOMIC_MAX(&P_wakeup[j].wakeup, wakeup_val);
            if(NeedToWakeup_flag) HYDRO_ATOMIC_STORE(NeedToWakeup_flag, 1);
            wakeup_sidecar_mark_device(WakeupDirty_view, j);
        }
    }
#endif

#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
#ifdef TRANSPORT_SUBCYCLE
    const volatile int cbe_rad_transport_pass=(substep_mode!=HYDRO_PAIR_HYDRO_PASS);
#else
    const volatile int cbe_rad_transport_pass=(substep_mode==HYDRO_PAIR_HYDRO_PASS);
#endif
    if(cbe_rad_transport_pass && Face_Area_Norm>0) {
        double N_out[3],dp_hat[3],v_face_phys[3],v_gas_face_phys[3];
        double vgeom_dot_n=0,veq_dot_n=0;
        for(int kd=0;kd<3;kd++) {
            N_out[kd]=-Face_Area_Vec[kd]/Face_Area_Norm;
            dp_hat[kd]=-kernel.dp[kd]*rinv;
#ifdef FREEZE_HYDRO
            v_face_phys[kd]=0;
            v_gas_face_phys[kd]=0;
#else
            v_face_phys[kd]=v_frame[kd]/All.cf_atime;
            v_gas_face_phys[kd]=0.5*(local.Vel[kd]+VelPred_j[kd])/All.cf_atime;
#endif
            vgeom_dot_n+=v_face_phys[kd]*N_out[kd];
            veq_dot_n+=(v_face_phys[kd]-v_gas_face_phys[kd])*N_out[kd];
        }
        const double beta_geom=vgeom_dot_n/C_LIGHT_CODE_REDUCED;
        const double beta_eq=veq_dot_n/C_LIGHT_CODE_REDUCED;
        double dt_i=local.CBE_Rad_dt_face,dt_j=get_particle_timestep_in_physical(j,P);
#ifdef TRANSPORT_SUBCYCLE
        dt_i*=All.Transport_Subcycle_dt_fraction; dt_j*=All.Transport_Subcycle_dt_fraction;
#endif
        const double rhoi=local.Density*All.cf_a3inv,rhoj=CellP[j].Density*All.cf_a3inv;
        const double invVi=All.cf_a3inv/V_i,invVj=All.cf_a3inv/V_j;
        for(int kf=0;kf<N_RT_FREQ_BINS;kf++) for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) {
            double ri[9],rj[9],ff[9],fs=0;
            for(int km=0;km<9;km++) { ri[km]=local.CBE_Rad_moments_pred[kf][kb][km]; rj[km]=CellP[j].CBE_Rad_moments_pred[kf][kb][km]; }
            double Si=0,Sj=0;
#ifdef RT_INFRARED
            if(kf==RT_FREQ_BIN_INFRARED) { Si=local.CBE_Rad_IR_S_pred[kb]; Sj=CellP[j].CBE_Rad_IR_S_pred[kb]; }
#endif
            const double ei_center=ri[0]*invVi,ej_center=rj[0]*invVj;
#ifdef CBE_INTEGRATOR_WITHGRADIENTS
            const double off_i[3]={-0.5*kernel.dp[0],-0.5*kernel.dp[1],-0.5*kernel.dp[2]};
            const double off_j[3]={ 0.5*kernel.dp[0], 0.5*kernel.dp[1], 0.5*kernel.dp[2]};
            const float *gsi=(const float*)0,*gsj=(const float*)0;
#ifdef RT_INFRARED
            if(kf==RT_FREQ_BIN_INFRARED) { gsi=&local.CBE_Rad_IR_S_gradients[kb][0]; gsj=&CellP[j].CBE_Rad_IR_S_gradients[kb][0]; }
#endif
            double rif[9],rjf[9],Sif=Si,Sjf=Sj;
            cbe_rad_reconstruct_face_row(ri,V_i,&local.CBE_Rad_gradients[kf][kb][0][0],off_i,
                v_face_phys,dt_i,All.cf_atime,C_LIGHT_CODE_REDUCED,Si,gsi,rif,Sif);
            cbe_rad_reconstruct_face_row(rj,V_j,&CellP[j].CBE_Rad_gradients[kf][kb][0][0],off_j,
                v_face_phys,dt_j,All.cf_atime,C_LIGHT_CODE_REDUCED,Sj,gsj,rjf,Sjf);
            for(int km=0;km<9;km++) { ri[km]=rif[km]; rj[km]=rjf[km]; }
            Si=Sif; Sj=Sjf;
#endif
            cbe_rad_ugks_face_flux(ri,rj,invVi,invVj,N_out,dp_hat,ei_center,ej_center,beta_geom,beta_eq,C_LIGHT_CODE_REDUCED,
                rhoi,rhoj,local.Rad_Kappa[kf],CellP[j].Rad_Kappa[kf],
                dt_i,dt_j,kernel.r*All.cf_atime,Si,Sj,ff,fs);
            for(int km=0;km<9;km++) out.CBE_Rad_moments_dt[kf][kb][km]-=Face_Area_Norm*ff[km];
#ifdef RT_INFRARED
            if(kf==RT_FREQ_BIN_INFRARED) out.CBE_Rad_IR_S_dt[kb]-=Face_Area_Norm*fs;
#endif
        }
    }
#endif

#ifdef GENERAL_RELATIVITY
    face_vel_i += dot(local.VelCoord, n_unit); face_vel_j += dot(grj.VelCoord_j, n_unit); /* GR: coordinate (dx/dt) velocities of the mesh-generating points */
#else
    face_vel_i += dot(local.Vel, n_unit); face_vel_j += dot(VelPred_j, n_unit);
#endif
    face_vel_i /= All.cf_atime; face_vel_j /= All.cf_atime;
#if defined(HYDRO_EXPLICIT_SWEPT_VOLUME) || defined(HYDRO_SHIFTED_FACE_CENTROID) || defined(HYDRO_LLOYD_STEERING_CHI)
    face_area_dot_vel = dot(v_frame, n_unit) / All.cf_atime;
#else
    face_area_dot_vel = rinv * (-s_i * face_vel_j + s_j * face_vel_i);
#endif
#ifdef HYDRO_PAIR_SUBSTEP_REUSES_RIEMANN
    if(substep_mode == HYDRO_PAIR_SUBSTEP_LATER) {return;} /* a later transport sub-step needs only the face geometry and velocities */
#endif

    double v2_approach = 0;
    double vdotr2_phys = kernel.vdotr2;
    if(All.ComovingIntegrationOn) { vdotr2_phys -= All.cf_hubble_a2 * r2; }
    vdotr2_phys *= 1.0 / (kernel.r * All.cf_atime);
    if(vdotr2_phys < 0) { v2_approach = vdotr2_phys * vdotr2_phys; }
    double vdotf2_phys = face_vel_i - face_vel_j;
    if(vdotf2_phys < 0) { v2_approach = DMAX(v2_approach, vdotf2_phys * vdotf2_phys); }

#if HYDRO_REGULAR_GRID_LUNA_RIEMANN
    if(!(substep_mode == HYDRO_PAIR_SUBSTEP_LATER))
    {
        const double inv_a  = 1.0 / All.cf_atime;
        const double a2inv  = All.cf_a2inv;
        const double a3inv  = All.cf_a3inv;
        const double g_fac  = a3inv * inv_a; /* code d(rho)/dx_code -> phys d(rho_phys)/dx_phys */
        const double dt_j_p = get_particle_timestep_in_physical(j, P);
        double dt_pair = local.dt_hydrostep_i;
        if(dt_j_p > 0.0 && (dt_pair <= 0.0 || dt_j_p < dt_pair)) { dt_pair = dt_j_p; }
        const double half_dt_pair = (dt_pair > 0.0) ? (0.5 * dt_pair) : 0.0;

        gizmo_regular_grid::PrimState W_i_rg{}, W_j_rg{};
        W_i_rg.rho = (double)local.Density * a3inv;
        W_i_rg.v   = Vec3<double>{(double)local.Vel[0] * inv_a,
                                  (double)local.Vel[1] * inv_a,
                                  (double)local.Vel[2] * inv_a};
        W_i_rg.P   = Pressure_i * a3inv;

        W_j_rg.rho = (double)CellP[j].Density * a3inv;
        W_j_rg.v   = Vec3<double>{(double)VelPred_j[0] * inv_a,
                                  (double)VelPred_j[1] * inv_a,
                                  (double)VelPred_j[2] * inv_a};
        W_j_rg.P   = Pressure_j * a3inv;
        /* Strang-split gravity (G(dt/2) o H(dt) o G(dt/2)): local.Vel and VelPred_j
         * already carry the opening half-step gravity kick from do_first_halfstep_kick
         * (including PMGRID), so the MUSCL-Hancock predictor advances pure hydro only. */

        const Vec3<double> grho_i{(double)local.Gradients.Density[0] * g_fac,
                                  (double)local.Gradients.Density[1] * g_fac,
                                  (double)local.Gradients.Density[2] * g_fac};
        const Vec3<double> gP_i{(double)local.Gradients.Pressure[0] * g_fac,
                                (double)local.Gradients.Pressure[1] * g_fac,
                                (double)local.Gradients.Pressure[2] * g_fac};
        const Vec3<double> grho_j{(double)CellP[j].Gradients.Density[0] * g_fac,
                                  (double)CellP[j].Gradients.Density[1] * g_fac,
                                  (double)CellP[j].Gradients.Density[2] * g_fac};
        const Vec3<double> gP_j{(double)CellP[j].Gradients.Pressure[0] * g_fac,
                                (double)CellP[j].Gradients.Pressure[1] * g_fac,
                                (double)CellP[j].Gradients.Pressure[2] * g_fac};
        Mat3<double> gv_i{}, gv_j{};
        for(int kv = 0; kv < 3; kv++) {
            for(int kd = 0; kd < 3; kd++) {
                gv_i[kv][kd] = (double)local.Gradients.Velocity[kv][kd] * a2inv;
                gv_j[kv][kd] = (double)CellP[j].Gradients.Velocity[kv][kd] * a2inv;
            }
        }
        const Vec3<double> dp_phys = kernel.dp * All.cf_atime;
        const double gamma_rg = (local.GammaEos > 1.0001) ? (double)local.GammaEos : (double)GAMMA_DEFAULT;
#ifdef HYDRO_REGULAR_GRID_HLL
        constexpr bool rg_use_hll = true;
#else
        constexpr bool rg_use_hll = false;
#endif
        double sm_face = 0.0, pm_face = 0.0, smax_face = 0.0;
        const gizmo_regular_grid::ConsFlux rg_flux = gizmo_regular_grid::compute_pair_flux_into_i(
            W_i_rg, grho_i, gv_i, gP_i,
            W_j_rg, grho_j, gv_j, gP_j,
            dp_phys, Face_Area_Vec, Face_Area_Norm,
            gamma_rg, half_dt_pair, NUMDIMS, rg_use_hll,
            sm_face, pm_face, smax_face);

        Riemann_out.S_M = sm_face;
        Riemann_out.P_M = pm_face;
        Riemann_vec.L.p = W_j_rg.P / a3inv;
        Riemann_vec.R.p = W_i_rg.P / a3inv;
        Riemann_vec.L.rho = W_j_rg.rho / a3inv;
        Riemann_vec.R.rho = W_i_rg.rho / a3inv;
        if(2.0 * smax_face > kernel.vsig) { kernel.vsig = 2.0 * smax_face; }

        Fluxes.rho = rg_flux.rho;
        Fluxes.v   = rg_flux.mom;
        Fluxes.p   = rg_flux.ene;
#ifdef TURB_DIFF_METALS
        mdot_estimated = fabs(rg_flux.rho);
#endif
#if defined(COSMIC_RAY_FLUID) && defined(HYDRO_MESHLESS_FINITE_VOLUME)
        for(k = 0; k < N_CR_PARTICLE_BINS; k++) {
            if(Fluxes.rho < 0) {
                Fluxes.CosmicRayPressure[k] = Fluxes.rho * (local.CosmicRayPressure[k] * V_i / ((GAMMA_COSMICRAY(k) - 1.) * local.Mass));
            } else {
                Fluxes.CosmicRayPressure[k] = Fluxes.rho * (CosmicRayPressure_j[k] * V_j / ((GAMMA_COSMICRAY(k) - 1.) * P[j].Mass));
            }
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
            for(int kAlf = 0; kAlf < 2; kAlf++) {
                if(Fluxes.rho < 0) {
                    Fluxes.CosmicRayAlfvenEnergy[k][kAlf] += local.CosmicRayAlfvenEnergy[k][kAlf] * Fluxes.rho / local.Mass;
                } else {
                    Fluxes.CosmicRayAlfvenEnergy[k][kAlf] += CellP[j].CosmicRayAlfvenEnergyPred[k][kAlf] * Fluxes.rho / P[j].Mass;
                }
            }
#endif
        }
#endif
#if defined(OUTPUT_SHOCK_MACH_NUMBER)
        {
            double dv_face_phys = face_vel_i - face_vel_j;
            if(dv_face_phys < 0 && Riemann_out.P_M > 0) {
                double P_L_phys = W_j_rg.P;
                double P_R_phys = W_i_rg.P;
                if(P_L_phys > 0 && P_R_phys > 0) {
                    int upstream_is_L = (P_L_phys <= P_R_phys);
                    double P_up   = upstream_is_L ? P_L_phys : P_R_phys;
                    double cs_up  = upstream_is_L ? kernel.sound_j : kernel.sound_i;
                    double rho_up = upstream_is_L ? W_j_rg.rho : W_i_rg.rho;
                    if(cs_up > 0 && rho_up > 0) {
                        double pjump = Riemann_out.P_M / P_up;
                        if(pjump > 1.05) {
                            double mach2_RH = ((gamma_rg + 1.0) * pjump + (gamma_rg - 1.0)) / (2.0 * gamma_rg);
                            double mach_RH = (mach2_RH > 1.0) ? sqrt(mach2_RH) : 1.0;
                            if(mach_RH > 1.0 && mach_RH > out.MaxShockMachNumber) {
                                out.MaxShockMachNumber = (MyFloat)mach_RH;
                            }
                        }
                    }
                }
            }
        }
#endif
        return;
    }
#endif /* HYDRO_REGULAR_GRID_LUNA_RIEMANN */

    volatile int recon_mode = 1; /* volatile: nvc++ may otherwise fold this runtime gate to its initializer inside device code */
#if defined(GALSF) || defined(COOLING)
    if(fabs(vdotr2_phys) * UNIT_VEL_IN_KMS > 1000.) { recon_mode = 0; }
#endif
    if(leak_vs_tol > 1) { recon_mode = 0; }

#ifdef GENERAL_RELATIVITY /* GR: the Riemann problem is solved on the primitive (rest-mass) density; the limiter flag of j applies to the pair */
    const int gr_limiter = grj.gr_limiter_j;
    double rho_i = local.RestMassDensity, rho_j = gr_get_primitive_density(CellP[j].Density, CellP[j].VelPred, &(CellP[j].gr), CellP[j].gr.limiter);
#else
    double rho_i = local.Density, rho_j = CellP[j].Density;
#endif
    double P_i = Pressure_i, P_j = Pressure_j;
#if defined(HYDRO_FACE_VOLUME_RECONSTRUCTION_CORRECTION)
    if(Vi_inv_corr * Vj_inv_corr < 0.999) { recon_mode = 0; }
    rho_i *= Vi_inv_corr; P_i *= Vi_inv_corr;
    rho_j *= Vj_inv_corr; P_j *= Vj_inv_corr;
#endif

    int scalar_recon_mode = recon_mode;
#if defined(EOS_ELASTIC) && defined(EOS_TYPES_DEFAULTGAS_AND_SOLIDS) && defined(HYDRO_MESHLESS_FINITE_MASS)
    /* a face between the gas and a solid that carries shear: neither side's gradients extrapolate meaningfully into the other
       material, so the Riemann problem takes the cell-centred hydrodynamic states (magnetic fields are still reconstructed); the
       velocity is still reconstructed first, for the jump the elastic impedance dissipation acts on */
    int solid_i = solid_material_is_elastic(local.CompositionType), solid_j = solid_material_is_elastic(CellP[j].CompositionType);
    volatile int gas_solid_interface = (solid_i != solid_j) && (solid_material_of(solid_i ? local.CompositionType : CellP[j].CompositionType).ShearModulus > 0); /* volatile: a runtime gate in device code */
    if(gas_solid_interface) {scalar_recon_mode = 0;}
#endif
#if HYDRO_REGULAR_GRID_CONSERVED_UPDATE && !HYDRO_REGULAR_GRID_LUNA_RIEMANN
    {
        /* Fixed regular grid with non-ideal EOS / KT solver (non-MHD, non-GR):
         * linear midpoint MUSCL reconstruction with half-step primitive predictor,
         * without reconstruct_face_states's pairwise Qmed clipping. */
        const double dt_j_p = get_particle_timestep_in_physical(j, P);
        double dt_pair = local.dt_hydrostep_i;
        if(dt_j_p > 0.0 && (dt_pair <= 0.0 || dt_j_p < dt_pair)) { dt_pair = dt_j_p; }
        const double half_dt_pair = (dt_pair > 0.0) ? (0.5 * dt_pair) : 0.0;
        const double inv_a = 1.0 / All.cf_atime, a2inv = All.cf_a2inv, a3inv = All.cf_a3inv;
        const double g_fac = a3inv * inv_a;
#ifdef EOS_GENERAL
        /* the predictor advances the pressure with rho c_s^2 div(v): for a general (tabulated, barotropic, ...) EOS that is not
           gamma P, so each side takes the index rho c_s^2 / P from its own sound speed (the one its Riemann state carries) */
        double gamma_rg = (P_i > 0 && rho_i > 0) ? (rho_i * (double)kernel.sound_i * (double)kernel.sound_i / P_i) : 0.0;
        if(!(gamma_rg > 0.0) || !isfinite(gamma_rg)) {gamma_rg = (local.GammaEos > 1.0001) ? (double)local.GammaEos : (double)GAMMA_DEFAULT;}
#else
        const double gamma_rg = (local.GammaEos > 1.0001) ? (double)local.GammaEos : (double)GAMMA_DEFAULT;
#endif

        gizmo_regular_grid::PrimState W_i_rg{
            rho_i * a3inv,
            Vec3<double>{(double)local.Vel[0] * inv_a, (double)local.Vel[1] * inv_a, (double)local.Vel[2] * inv_a},
            P_i * a3inv};
        gizmo_regular_grid::PrimState W_j_rg{
            rho_j * a3inv,
            Vec3<double>{(double)VelPred_j[0] * inv_a, (double)VelPred_j[1] * inv_a, (double)VelPred_j[2] * inv_a},
            P_j * a3inv};
        Mat3<double> gv_i{}, gv_j{};
        for(int kv = 0; kv < 3; kv++) for(int kd = 0; kd < 3; kd++) {
            gv_i[kv][kd] = (double)local.Gradients.Velocity[kv][kd] * a2inv;
            gv_j[kv][kd] = (double)CellP[j].Gradients.Velocity[kv][kd] * a2inv;
        }
        const Vec3<double> grho_i{(double)local.Gradients.Density[0] * g_fac,
                                  (double)local.Gradients.Density[1] * g_fac,
                                  (double)local.Gradients.Density[2] * g_fac};
        const Vec3<double> gP_i{(double)local.Gradients.Pressure[0] * g_fac,
                                (double)local.Gradients.Pressure[1] * g_fac,
                                (double)local.Gradients.Pressure[2] * g_fac};
        const Vec3<double> grho_j{(double)CellP[j].Gradients.Density[0] * g_fac,
                                  (double)CellP[j].Gradients.Density[1] * g_fac,
                                  (double)CellP[j].Gradients.Density[2] * g_fac};
        const Vec3<double> gP_j{(double)CellP[j].Gradients.Pressure[0] * g_fac,
                                (double)CellP[j].Gradients.Pressure[1] * g_fac,
                                (double)CellP[j].Gradients.Pressure[2] * g_fac};
        const auto Wh_i = gizmo_regular_grid::muscl_hancock_predict(W_i_rg, grho_i, gv_i, gP_i, gamma_rg, half_dt_pair, NUMDIMS);
        const double gamma_eos_j = (double)CellP[j].gamma_eos_value();
#ifdef EOS_GENERAL
        double gamma_rg_j = (P_j > 0 && rho_j > 0) ? (rho_j * (double)kernel.sound_j * (double)kernel.sound_j / P_j) : 0.0; /* as for side i */
        if(!(gamma_rg_j > 0.0) || !isfinite(gamma_rg_j)) {gamma_rg_j = (gamma_eos_j > 1.0001) ? gamma_eos_j : (double)GAMMA_DEFAULT;}
#else
        const double gamma_rg_j = (gamma_eos_j > 1.0001) ? gamma_eos_j : (double)GAMMA_DEFAULT; /* each side with its own index */
#endif
        const auto Wh_j = gizmo_regular_grid::muscl_hancock_predict(W_j_rg, grho_j, gv_j, gP_j, gamma_rg_j, half_dt_pair, NUMDIMS);
        const Vec3<double> off_i_phys = Vec3<double>{distance_from_i[0], distance_from_i[1], distance_from_i[2]} * All.cf_atime;
        const Vec3<double> off_j_phys = Vec3<double>{distance_from_j[0], distance_from_j[1], distance_from_j[2]} * All.cf_atime;
        const auto Wf_i = gizmo_regular_grid::reconstruct_face_muscl(W_i_rg, Wh_i, grho_i, gv_i, gP_i, off_i_phys);
        const auto Wf_j = gizmo_regular_grid::reconstruct_face_muscl(W_j_rg, Wh_j, grho_j, gv_j, gP_j, off_j_phys);

        Riemann_vec.R.rho = Wf_i.rho / a3inv;
        Riemann_vec.L.rho = Wf_j.rho / a3inv;
        Riemann_vec.R.p   = Wf_i.P / a3inv;
        Riemann_vec.L.p   = Wf_j.P / a3inv;
        Riemann_vec.R.v   = Wf_i.v * All.cf_atime - v_frame;
        Riemann_vec.L.v   = Wf_j.v * All.cf_atime - v_frame;
#ifdef EOS_GENERAL
        const Vec3<double> off_i_c{distance_from_i[0], distance_from_i[1], distance_from_i[2]};
        const Vec3<double> off_j_c{distance_from_j[0], distance_from_j[1], distance_from_j[2]};
        const Vec3<double> gu_i{(double)local.Gradients.InternalEnergy[0],
                                (double)local.Gradients.InternalEnergy[1],
                                (double)local.Gradients.InternalEnergy[2]};
        const Vec3<double> gu_j{(double)CellP[j].Gradients.InternalEnergy[0],
                                (double)CellP[j].Gradients.InternalEnergy[1],
                                (double)CellP[j].Gradients.InternalEnergy[2]};
        const Vec3<double> gcs_i{(double)local.Gradients.SoundSpeed[0],
                                 (double)local.Gradients.SoundSpeed[1],
                                 (double)local.Gradients.SoundSpeed[2]};
        const Vec3<double> gcs_j{(double)CellP[j].Gradients.SoundSpeed[0],
                                 (double)CellP[j].Gradients.SoundSpeed[1],
                                 (double)CellP[j].Gradients.SoundSpeed[2]};
        Riemann_vec.R.u  = local.InternalEnergyPred + dot(gu_i, off_i_c);
        Riemann_vec.L.u  = CellP[j].InternalEnergyPred + dot(gu_j, off_j_c);
        if(!(Riemann_vec.R.u > 0)) { Riemann_vec.R.u = local.InternalEnergyPred; }
        if(!(Riemann_vec.L.u > 0)) { Riemann_vec.L.u = CellP[j].InternalEnergyPred; }
        Riemann_vec.R.cs = kernel.sound_i + dot(gcs_i, off_i_c);
        Riemann_vec.L.cs = kernel.sound_j + dot(gcs_j, off_j_c);
        if(!(Riemann_vec.R.cs > 0)) { Riemann_vec.R.cs = kernel.sound_i; }
        if(!(Riemann_vec.L.cs > 0)) { Riemann_vec.L.cs = kernel.sound_j; }
#endif
    }
#else
#ifdef GENERAL_RELATIVITY
    reconstruct_face_states(rho_i, local.Gradients.RestMassDensity, rho_j, CellP[j].Gradients.RestMassDensity,
                            distance_from_i, distance_from_j, &Riemann_vec.L.rho, &Riemann_vec.R.rho, scalar_recon_mode);
#else
    reconstruct_face_states(rho_i, local.Gradients.Density, rho_j, CellP[j].Gradients.Density,
                            distance_from_i, distance_from_j, &Riemann_vec.L.rho, &Riemann_vec.R.rho, scalar_recon_mode);
#endif
    reconstruct_face_states(P_i, local.Gradients.Pressure, P_j, CellP[j].Gradients.Pressure,
                            distance_from_i, distance_from_j, &Riemann_vec.L.p, &Riemann_vec.R.p, scalar_recon_mode);
#ifdef EOS_GENERAL
    reconstruct_face_states(local.InternalEnergyPred, local.Gradients.InternalEnergy,
                            CellP[j].InternalEnergyPred, CellP[j].Gradients.InternalEnergy,
                            distance_from_i, distance_from_j, &Riemann_vec.L.u, &Riemann_vec.R.u, scalar_recon_mode);
    reconstruct_face_states(kernel.sound_i, local.Gradients.SoundSpeed, kernel.sound_j, CellP[j].Gradients.SoundSpeed,
                            distance_from_i, distance_from_j, &Riemann_vec.L.cs, &Riemann_vec.R.cs, scalar_recon_mode);
#endif
    volatile int vel_recon_mode = recon_mode;
#ifdef HYDRO_STENCIL_LIMITER_SIGNED_GATE
    if(vel_recon_mode != 0) {vel_recon_mode = 3;} /* signed velocity, distinct from positive scalars and strict MHD */
#endif
    for(k=0; k<3; k++) {
#ifdef GENERAL_RELATIVITY
        /* GR: reconstruct the spatial four-velocity W*v and solve the Riemann problem in the lab frame, passing the face velocity separately */
        reconstruct_face_states(local.FourVelocity[k], local.Gradients.Velocity[k], grj.FourVelocity_j[k], CellP[j].Gradients.Velocity[k],
                                distance_from_i, distance_from_j, &Riemann_vec.L.v[k], &Riemann_vec.R.v[k], vel_recon_mode);
#else
        /* reconstruct the velocity relative to the face: the limiter keeps a value's sign, and a velocity's sign depends on the frame */
        reconstruct_face_states(local.Vel[k] - v_frame[k], local.Gradients.Velocity[k], VelPred_j[k] - v_frame[k], CellP[j].Gradients.Velocity[k],
                                distance_from_i, distance_from_j, &Riemann_vec.L.v[k], &Riemann_vec.R.v[k], vel_recon_mode);
#endif
    }
#if defined(HYDRO_SHIFTED_FACE_CENTROID) && (NUMDIMS > 1)
    if(recon_mode != 0) {
        if(scalar_recon_mode != 0) {
            double drho_p = 0.0, dp_p = 0.0;
            for(int kd = 0; kd < 3; kd++) {
                drho_p += 0.5 * ((double)local.Gradients.Density[kd]  + (double)CellP[j].Gradients.Density[kd])  * dc_perp[kd];
                dp_p   += 0.5 * ((double)local.Gradients.Pressure[kd] + (double)CellP[j].Gradients.Pressure[kd]) * dc_perp[kd];
            }
            const double rho_fl = 0.25 * DMIN(rho_i, rho_j);
            const double p_fl   = 0.25 * DMIN(P_i, P_j);
            if(Riemann_vec.L.rho + drho_p > rho_fl && Riemann_vec.R.rho + drho_p > rho_fl) {
                Riemann_vec.L.rho += drho_p;
                Riemann_vec.R.rho += drho_p;
            }
            if(Riemann_vec.L.p + dp_p > p_fl && Riemann_vec.R.p + dp_p > p_fl) {
                Riemann_vec.L.p += dp_p;
                Riemann_vec.R.p += dp_p;
            }
        }
        for(k = 0; k < 3; k++) {
            double dv_p = 0.0;
            for(int kd = 0; kd < 3; kd++) {
                dv_p += 0.5 * ((double)local.Gradients.Velocity[k][kd] + (double)CellP[j].Gradients.Velocity[k][kd]) * dc_perp[kd];
            }
#ifdef HYDRO_MESHLESS_FINITE_VOLUME
            Riemann_vec.L.v[k] += dv_p;
            Riemann_vec.R.v[k] += dv_p;
#else
            v_frame[k] += dv_p;
#endif
        }
#ifndef HYDRO_MESHLESS_FINITE_VOLUME
        face_area_dot_vel = dot(v_frame, n_unit) / All.cf_atime;
#endif
    }
#endif
#endif /* HYDRO_REGULAR_GRID_CONSERVED_UPDATE && !HYDRO_REGULAR_GRID_LUNA_RIEMANN */
#ifdef GENERAL_RELATIVITY
    Riemann_vec.v_frame = v_frame;
#endif
    face_velocity_jump = Riemann_vec.R.v - Riemann_vec.L.v; /* the reconstructed jump (i minus j), before any fallback below resets the states */
#if defined(EOS_ELASTIC) && defined(EOS_TYPES_DEFAULTGAS_AND_SOLIDS) && defined(HYDRO_MESHLESS_FINITE_MASS)
    if(gas_solid_interface) {Riemann_vec.R.v = local.Vel - v_frame; Riemann_vec.L.v = VelPred_j - v_frame;} /* cell-centred, like the scalars above */
#endif
#ifdef MAGNETIC
    int flag_cg_i = 1, flag_cg_j = 1, skip_mg_solve = 1;
#ifdef MHD_CONSTRAINED_GRADIENT
    flag_cg_i = (local.ConditionNumber < 0) ? 0 : 1;
    flag_cg_j = CellP[j].FlagForConstrainedGradients;
#endif
#ifdef MHD_MODIFIED_GRADIENT
    skip_mg_solve = All.Flag_SkipMGSolve;
#endif
    const int slim_mode = mhd_B_face_limiter_mode(flag_cg_i, flag_cg_j, skip_mg_solve);
    for(k=0; k<3; k++) {
        reconstruct_face_states(local.BPred[k], local.Gradients.B[k], BPred_j[k], CellP[j].Gradients.B[k],
                                distance_from_i, distance_from_j, &Riemann_vec.L.B[k], &Riemann_vec.R.B[k], slim_mode);
    }
#ifdef MHD_MODIFIED_GRADIENT
    double mg_face_Bn = 0; int mg_face_Bn_set = 0;   /* the corrected face-normal B on an MG-solve face (see below) */
    {
        /* MG correction (Tu et al. 2026). On an MG-solve step, mg_gradient_correction.cc assembled its RHS
         * from pairwise-limited reconstruct_face_states() (mode 1), matching the reconstruction above to
         * floating-point roundoff, so shifting both face states along the face area vector A by
         * (c_j - c_i) kappa A (kappa = mg_face_shift_factor) zeroes the cell face-sum divergence without
         * unbounded linear extrapolation across high-contrast faces. On steps without an applied solve
         * (Flag_SkipMGSolve != 0), the c of the last solve is reused with the current kappa, capped by the
         * cells' envelopes, matching the constrained-gradient pass. */
        double mg_kappa = mg_face_shift_factor(r2, local.BPred.norm_sq(), BPred_j.norm_sq(), All.MG_RelativeFieldInvMeanB2);
        double mg_dc = mg_face_coefficient_difference(local.MG_cgcoeff, local.MG_piece_token, local.MG_envelope,
                                                      CellP[j].MG_cgcoeff, CellP[j].MG_piece_token, CellP[j].MG_envelope,
                                                      mg_kappa, Face_Area_Vec.norm_sq(), All.Flag_SkipMGSolve);
        Vec3<double> mg_dB_face = (mg_kappa * mg_dc) * Face_Area_Vec;
        Riemann_vec.R.B += mg_dB_face; Riemann_vec.L.B += mg_dB_face;
        if(!All.Flag_SkipMGSolve) {
            /* The solve zeroes the divergence of the face AVERAGE of the normal field. The 1D Riemann problem
             * has one normal field, and HLLD estimates its wavespeeds from the one-sided states before
             * averaging, so both sides carry the corrected average, here and on the fallback paths below. */
            double Bn_R = 0, Bn_L = 0;
            for(k=0; k<3; k++) {Bn_R += Riemann_vec.R.B[k] * n_unit[k]; Bn_L += Riemann_vec.L.B[k] * n_unit[k];}
            mg_face_Bn = 0.5 * (Bn_R + Bn_L); mg_face_Bn_set = 1;
            mg_set_common_face_normal(Riemann_vec, n_unit, mg_face_Bn);
        }
    }
#endif
#ifdef DIVBCLEANING_DEDNER
    reconstruct_face_states(local.PhiPred, local.Gradients.Phi, PhiPred_j, CellP[j].Gradients.Phi,
                            distance_from_i, distance_from_j, &Riemann_vec.L.phi, &Riemann_vec.R.phi, 2);
#endif
#endif

#ifdef GENERAL_RELATIVITY
    /* metric at the face position (j is the origin of distance_from_j; the metric takes the nearest periodic image itself) */
    Vec3<double> xface = P[j].Pos + Vec3<double>{distance_from_j[0], distance_from_j[1], distance_from_j[2]};
    set_metric_coefficients(xface, &(Riemann_vec.gr));
    if((Riemann_vec.gr.alpha < 1e-3) || isnan(Riemann_vec.gr.alpha)) {set_metric_coefficients(P[j].Pos, &(Riemann_vec.gr));} /* too close to a singularity: use the metric of j */
    /* convert the reconstructed four-velocities back to three-velocities with the face metric */
    double WfaceL = sqrt(1 + Riemann_vec.gr.gamma.quad(Riemann_vec.L.v)), WfaceR = sqrt(1 + Riemann_vec.gr.gamma.quad(Riemann_vec.R.v));
    Riemann_vec.L.v /= WfaceL; Riemann_vec.R.v /= WfaceR;
    /* reconstructed velocity magnitude (unphysical values revert to constant states for stability) */
    double v_check = DMAX(Riemann_vec.gr.gamma.quad(Riemann_vec.L.v), Riemann_vec.gr.gamma.quad(Riemann_vec.R.v));
    if(gr_limiter == 1) { /* these calls limit the velocities in place to the maximum allowed Lorentz factor */
        lorentz_factor(Riemann_vec.gr.gamma, Riemann_vec.L.v, gr_limiter);
        lorentz_factor(Riemann_vec.gr.gamma, Riemann_vec.R.v, gr_limiter);
        lorentz_factor(Riemann_vec.gr.gamma, Riemann_vec.v_frame, gr_limiter);
    }
    double press_tot_limiter = MAX_REAL_NUMBER, v_lim = 1. - MIN_REAL_NUMBER;
    if(gr_limiter == 1) {v_lim = 1. - 1./((double)GR_GAMMA_LIMITER*(double)GR_GAMMA_LIMITER);} /* v^2 at the maximum Lorentz factor: Gamma = (1 - v^2)^(-1/2) */
    if(v_check >= v_lim) {press_tot_limiter = 0.;} /* forces the first-order reconstruction */
    (void)v2_approach;
#else
    double press_i_tot = Pressure_i + local.Density * v2_approach;
    double press_j_tot = Pressure_j + CellP[j].Density * v2_approach;
#ifdef MAGNETIC
    press_i_tot += 0.5 * kernel.b2_i * fac_magnetic_pressure;
    press_j_tot += 0.5 * kernel.b2_j * fac_magnetic_pressure;
#endif
    double press_tot_limiter;
#ifdef MAGNETIC
    press_tot_limiter = 2.0 * 1.1 * All.cf_a3inv * (press_i_tot + press_j_tot);
#else
    press_tot_limiter = 1.1 * All.cf_a3inv * DMAX(press_i_tot, press_j_tot);
#endif
#if defined(EOS_GENERAL) || defined(HYDRO_MESHLESS_FINITE_VOLUME)
    press_tot_limiter *= 2.0;
#endif
#if (SLOPE_LIMITER_TOLERANCE == 2)
    press_tot_limiter *= 100.0;
#endif
    if(recon_mode == 0) {
        press_tot_limiter = DMAX(press_tot_limiter,
                                 DMAX(DMAX(Pressure_i, Pressure_j),
                                      2. * DMAX(local.Density, CellP[j].Density) * v2_approach));
    }
#if defined(EOS_TILLOTSON) || defined(EOS_ELASTIC) || defined(EOS_ANEOS)
    press_tot_limiter = 1.e10 * (press_tot_limiter + 1.);
#endif
#endif /* GENERAL_RELATIVITY */

#ifdef GENERAL_RELATIVITY
#define HYDRO_CORE_RIEMANN_SOLVER(ptl) gr_riemann_solver(Riemann_vec, &Riemann_out, n_unit, gr_limiter)
#elif defined(TRANSPORT_SUBCYCLE) && defined(HYDRO_MESHLESS_FINITE_MASS) && !defined(EOS_ELASTIC)
#define HYDRO_CORE_RIEMANN_SOLVER(ptl) Riemann_solver<IsSubstep>(Riemann_vec, &Riemann_out, n_unit, (ptl))
#else
#define HYDRO_CORE_RIEMANN_SOLVER(ptl) Riemann_solver<false>(Riemann_vec, &Riemann_out, n_unit, (ptl))
#endif
    HYDRO_CORE_RIEMANN_SOLVER(press_tot_limiter);
    if((Riemann_out.P_M < 0) || (isnan(Riemann_out.P_M)) || (Riemann_out.P_M > 1.4 * press_tot_limiter))
    {
        /* retry with linear reconstruction */
        Riemann_vec.R.p = Pressure_i; Riemann_vec.L.p = Pressure_j;
#ifdef GENERAL_RELATIVITY
        Riemann_vec.R.rho = rho_i; Riemann_vec.L.rho = rho_j;
        Riemann_vec.R.v = local.FourVelocity; Riemann_vec.L.v = grj.FourVelocity_j;
        WfaceL = sqrt(1 + Riemann_vec.gr.gamma.quad(Riemann_vec.L.v)); WfaceR = sqrt(1 + Riemann_vec.gr.gamma.quad(Riemann_vec.R.v));
        Riemann_vec.L.v /= WfaceL; Riemann_vec.R.v /= WfaceR;
#else
        Riemann_vec.R.rho = local.Density; Riemann_vec.L.rho = CellP[j].Density;
        Riemann_vec.R.v = local.Vel - v_frame; Riemann_vec.L.v = VelPred_j - v_frame;
#endif
#ifdef MAGNETIC
        Riemann_vec.R.B = local.BPred; Riemann_vec.L.B = BPred_j;
#ifdef MHD_MODIFIED_GRADIENT
        if(mg_face_Bn_set) {mg_set_common_face_normal(Riemann_vec, n_unit, mg_face_Bn);}
#endif
#ifdef DIVBCLEANING_DEDNER
        Riemann_vec.R.phi = local.PhiPred; Riemann_vec.L.phi = PhiPred_j;
#endif
#endif
#ifdef EOS_GENERAL
        Riemann_vec.R.u = local.InternalEnergyPred; Riemann_vec.L.u = CellP[j].InternalEnergyPred;
        Riemann_vec.R.cs = kernel.sound_i; Riemann_vec.L.cs = kernel.sound_j;
#endif
        HYDRO_CORE_RIEMANN_SOLVER(1.4 * press_tot_limiter);
        if((Riemann_out.P_M < 0) || (isnan(Riemann_out.P_M)))
        {
            /* zero-velocity fallback */
            Riemann_vec.R.p = Pressure_i; Riemann_vec.L.p = Pressure_j;
#ifdef GENERAL_RELATIVITY
            Riemann_vec.R.rho = rho_i; Riemann_vec.L.rho = rho_j;
            Riemann_vec.R.v = Riemann_vec.v_frame; Riemann_vec.L.v = Riemann_vec.v_frame;
#else
            Riemann_vec.R.rho = local.Density; Riemann_vec.L.rho = CellP[j].Density;
            Riemann_vec.R.v = {}; Riemann_vec.L.v = {};
#endif
#ifdef MAGNETIC
            Riemann_vec.R.B = local.BPred; Riemann_vec.L.B = BPred_j;
#ifdef MHD_MODIFIED_GRADIENT
            if(mg_face_Bn_set) {mg_set_common_face_normal(Riemann_vec, n_unit, mg_face_Bn);}
#endif
#ifdef DIVBCLEANING_DEDNER
            Riemann_vec.R.phi = local.PhiPred; Riemann_vec.L.phi = PhiPred_j;
#endif
#endif
#ifdef EOS_GENERAL
            Riemann_vec.R.u = local.InternalEnergyPred; Riemann_vec.L.u = CellP[j].InternalEnergyPred;
            Riemann_vec.R.cs = kernel.sound_i; Riemann_vec.L.cs = kernel.sound_j;
#endif
            HYDRO_CORE_RIEMANN_SOLVER(2.0 * press_tot_limiter);
            if((Riemann_out.P_M < 0) || (isnan(Riemann_out.P_M)))
            {
#if defined(MAGNETIC) && defined(DIVBCLEANING_DEDNER)
                printf("Riemann Solver Failed to Find Positive Pressure!: Pmax=%g PL/M/R=%g/%g/%g Mi/j=%g/%g rhoL/R=%g/%g H_ij=%g/%g vL=%g/%g/%g vR=%g/%g/%g n_unit=%g/%g/%g BL=%g/%g/%g BR=%g/%g/%g phiL/R=%g/%g \n",
                       press_tot_limiter, Riemann_vec.L.p, Riemann_out.P_M, Riemann_vec.R.p,
                       local.Mass, P[j].Mass, Riemann_vec.L.rho, Riemann_vec.R.rho,
                       local.KernelRadius, P[j].KernelRadius,
                       local.Vel[0] - v_frame[0], local.Vel[1] - v_frame[1], local.Vel[2] - v_frame[2],
                       VelPred_j[0] - v_frame[0], VelPred_j[1] - v_frame[1], VelPred_j[2] - v_frame[2],
                       n_unit[0], n_unit[1], n_unit[2],
                       Riemann_vec.L.B[0], Riemann_vec.L.B[1], Riemann_vec.L.B[2],
                       Riemann_vec.R.B[0], Riemann_vec.R.B[1], Riemann_vec.R.B[2],
                       Riemann_vec.L.phi, Riemann_vec.R.phi);
#else
                printf("Riemann Solver Failed to Find Positive Pressure!: Pmax=%g PL/M/R=%g/%g/%g Mi/j=%g/%g rhoL/R=%g/%g vL=%g/%g/%g vR=%g/%g/%g n_unit=%g/%g/%g \n",
                       press_tot_limiter, Riemann_vec.L.p, Riemann_out.P_M, Riemann_vec.R.p,
                       local.Mass, P[j].Mass, Riemann_vec.L.rho, Riemann_vec.R.rho,
                       Riemann_vec.L.v[0], Riemann_vec.L.v[1], Riemann_vec.L.v[2],
                       Riemann_vec.R.v[0], Riemann_vec.R.v[1], Riemann_vec.R.v[2],
                       n_unit[0], n_unit[1], n_unit[2]);
#endif
                endrun(1234);
            }
        }
    }

#undef HYDRO_CORE_RIEMANN_SOLVER
#ifdef EOS_ELASTIC
    if(Face_Area_Norm > 0) { /* the face-frame signal speed of the final face states, summed over the cell's faces for the solids' finite-volume step limit (timestep.cc) */
        double signal_L = fabs(dot(Riemann_vec.L.v, n_unit)) / All.cf_atime + Riemann_vec.L.cs, signal_R = fabs(dot(Riemann_vec.R.v, n_unit)) / All.cf_atime + Riemann_vec.R.cs; /* face velocities are in code units here; the solver converts only its own copy */
        out.ElasticFaceSignalSum += Face_Area_Norm * DMAX(signal_L, signal_R);
    }
#endif
    if(!((Riemann_out.P_M > 0) && (!isnan(Riemann_out.P_M)))) {
        /* nothing but bad riemann solutions found */
        memset(&Fluxes, 0, sizeof(struct Conserved_var_Riemann));
#ifdef DIVBCLEANING_DEDNER
        Riemann_out.phi_normal_mean = Riemann_out.phi_normal_db = 0;
#endif
        return;
    }

#ifndef GENERAL_RELATIVITY /* the GR solvers already return the fluxes in the lab (simulation) frame */
    if(All.ComovingIntegrationOn) { v_frame /= All.cf_atime; }
#ifdef TURB_DIFF_METALS
    mdot_estimated = Riemann_out.Mdot_estimated * Face_Area_Norm;
#endif
    if(dummy_pressure != 0) {
        Riemann_out.Fluxes.v -= dummy_pressure * n_unit;
        Riemann_out.Fluxes.p -= dummy_pressure * Riemann_out.S_M;
    }

#if defined(HYDRO_MESHLESS_FINITE_MASS) && defined(GALSF)
    kernel.vsig = 2. * Riemann_out.S_M + DMAX(0, face_vel_j - face_vel_i);
#endif
#if defined(TRANSPORT_SUBCYCLE) && defined(HYDRO_MESHLESS_FINITE_MASS) && !defined(GENERAL_RELATIVITY)
    if constexpr (IsSubstep) {
        return; /* compile-time DCE of hydro de-boost, Fluxes assignment, and entropic EOS switch on MFM transport sub-steps */
    } else if(substep_mode == HYDRO_PAIR_SUBSTEP_FIRST || substep_mode == HYDRO_PAIR_SUBSTEP_WAKEUP_ONLY || substep_mode == HYDRO_PAIR_SUBSTEP_COOLING_REPLAY) {
        return;
    }
#endif

    /* de-boost to simulation frame (Pakmor et al. 2011) */
    Riemann_out.Fluxes.p += dot(v_frame, Riemann_out.Fluxes.v);
#if defined(HYDRO_MESHLESS_FINITE_VOLUME)
    Riemann_out.Fluxes.p += 0.5 * v_frame.norm_sq() * Riemann_out.Fluxes.rho;
    Riemann_out.Fluxes.v += v_frame * Riemann_out.Fluxes.rho;
#endif
#ifdef MAGNETIC
    Riemann_out.Fluxes.B += -v_frame * Riemann_out.B_normal_corrected;
#endif
#endif /* GENERAL_RELATIVITY */

#if defined(HYDRO_MESHLESS_FINITE_VOLUME)
    Fluxes.rho = Face_Area_Norm * Riemann_out.Fluxes.rho;
#endif
    Fluxes.p = Face_Area_Norm * Riemann_out.Fluxes.p;
    Fluxes.v = Face_Area_Norm * Riemann_out.Fluxes.v;
#if defined(COSMIC_RAY_FLUID) && defined(HYDRO_MESHLESS_FINITE_VOLUME)
    for(k=0; k<N_CR_PARTICLE_BINS; k++) {
        if(Fluxes.rho < 0) {
            Fluxes.CosmicRayPressure[k] = Fluxes.rho * (local.CosmicRayPressure[k] * V_i / ((GAMMA_COSMICRAY(k) - 1.) * local.Mass));
        } else {
            Fluxes.CosmicRayPressure[k] = Fluxes.rho * (CosmicRayPressure_j[k] * V_j / ((GAMMA_COSMICRAY(k) - 1.) * P[j].Mass));
        }
#ifdef CRFLUID_EVOLVE_SCATTERINGWAVES
        for(int kAlf=0; kAlf<2; kAlf++) {
            if(Fluxes.rho < 0) {
                Fluxes.CosmicRayAlfvenEnergy[k][kAlf] += local.CosmicRayAlfvenEnergy[k][kAlf] * Fluxes.rho / local.Mass;
            } else {
                Fluxes.CosmicRayAlfvenEnergy[k][kAlf] += CellP[j].CosmicRayAlfvenEnergyPred[k][kAlf] * Fluxes.rho / P[j].Mass;
            }
        }
#endif
    }
#endif
#ifdef MAGNETIC
    Fluxes.B = Face_Area_Norm * Riemann_out.Fluxes.B;
    Fluxes.B_normal_corrected = -Riemann_out.B_normal_corrected * Face_Area_Norm;
#if defined(DIVBCLEANING_DEDNER) && defined(HYDRO_MESHLESS_FINITE_VOLUME)
    if(Fluxes.rho < 0) { Fluxes.phi = Fluxes.rho * Riemann_vec.R.phi; }
    else               { Fluxes.phi = Fluxes.rho * Riemann_vec.L.phi; }
#endif
#endif

/* the face entropic switch: on slow faces, replace the Riemann energy flux by the PdV form, unless that would move energy
   against the thermal ordering of the two sides. It edits only the isotropic (P_M) energy flux, so with EOS_ELASTIC the
   deviatoric-stress force and its work (added afterwards) are untouched. Which faces take it, and how their two sides are ordered,
   depends only on the materials of the two cells, never on which other equations of state the build also carries:
     gas - gas                                    ordered by P/rho, as in a gas-only build;
     two cells of the same Tillotson material     ordered by specific internal energy (P/rho does not order the thermal state of
                                                  condensed matter, and the energies of different materials are not comparable);
     two ANEOS-table cells (same or different)    ordered by temperature, which is comparable across tables; without a finite positive
                                                  temperature on both sides the face keeps the Riemann flux (unless the neighbour's
                                                  gradient matrix is ill-conditioned, which turns the PdV form on for every eligible face);
     every other face (gas - solid, two different Tillotson materials, Tillotson - ANEOS) keeps the Riemann energy flux.
   On a mixed face the switch could ask a cold condensed cell at a contact for more internal energy than it holds, and the positivity
   guard would then put energy back. */
#if defined(HYDRO_MESHLESS_FINITE_MASS) && !defined(HYDRO_DISABLE_ENTROPIC_FACE_SWITCH) && (SLOPE_LIMITER_TOLERANCE < 2) && (!(defined(EOS_TILLOTSON) || defined(EOS_ELASTIC) || defined(EOS_ANEOS)) || defined(EOS_ANEOS) || defined(EOS_TILLOTSON)) && !defined(GENERAL_RELATIVITY)
    {
        volatile int face_takes_switch = 1; /* volatile: a runtime gate in device code */
        volatile int face_thermal_order = 0; /* how the two sides are ordered: 0 P/rho, 1 specific internal energy, 2 temperature */
#if defined(EOS_TILLOTSON) || defined(EOS_ANEOS)
        const int branch_i = eos_branch_of(local.CompositionType), branch_j = eos_branch_of(CellP[j].CompositionType);
        if((branch_i == EOS_BRANCH_NONE) && (branch_j == EOS_BRANCH_NONE)) {face_thermal_order = 0;}
        else if((branch_i == EOS_BRANCH_TILLOTSON) && (branch_j == EOS_BRANCH_TILLOTSON) && (local.CompositionType == CellP[j].CompositionType)) {face_thermal_order = 1;}
        else if((branch_i == EOS_BRANCH_ANEOS) && (branch_j == EOS_BRANCH_ANEOS)) {face_thermal_order = 2;}
        else {face_takes_switch = 0;}
#endif
        double SM_over_ceff = fabs(Riemann_out.S_M) / DMIN(kernel.sound_i, kernel.sound_j);
        if(face_takes_switch && ((SM_over_ceff < epsilon_entropic_eos_big && All.ComovingIntegrationOn >= 0) || (leak_vs_tol > 1)))
        {
#ifdef MAGNETIC
            Riemann_out.P_M -= Riemann_out.Face_MagneticPressure;
#endif
            volatile int use_entropic_energy_equation = 1; /* volatile: nvc++ may otherwise fold this runtime gate to its initializer inside device code */
            double facenorm_pm = Riemann_out.P_M * Face_Area_Norm;
            double PdV_fac = Riemann_out.P_M * vdotr2_phys / All.cf_a2inv;
            double PdV_i = kernel.dwk_i * V_i * V_i * local.DrkernNgbFactor * PdV_fac;
            double PdV_j = kernel.dwk_j * V_j * V_j * P[j].DrkernNgbFactor * PdV_fac;
            double du_old = facenorm_pm * (Riemann_out.S_M + face_area_dot_vel);
            double du_new = 0.5 * (PdV_i - PdV_j + facenorm_pm * (face_vel_i + face_vel_j));
            double cnum2 = CellP[j].ConditionNumber * CellP[j].ConditionNumber;
            double epsilon_threshold_entropic_eos_ratio = 1.001;
            double thermal_order_i = Pressure_i / local.Density, thermal_order_j = Pressure_j / CellP[j].Density;
#if defined(EOS_TILLOTSON) || defined(EOS_ANEOS)
            if(face_thermal_order == 1) {thermal_order_i = local.InternalEnergyPred; thermal_order_j = CellP[j].InternalEnergyPred;}
#endif
#ifdef EOS_ANEOS
            if(face_thermal_order == 2) /* a tabulated condensed-matter EOS: P/rho does not order the thermal state (a cold compressed cell can have the larger P/rho) */
            {
                thermal_order_i = local.Temperature; thermal_order_j = CellP[j].Temperature;
                if(!(thermal_order_i > 0 && thermal_order_j > 0 && isfinite(thermal_order_i) && isfinite(thermal_order_j))) {use_entropic_energy_equation = 0;}
            }
#endif
            if(use_entropic_energy_equation && SM_over_ceff > epsilon_entropic_eos_small && cnum2 < cnumcrit2)
            {
                if(thermal_order_i > epsilon_threshold_entropic_eos_ratio * thermal_order_j)
                {
                    double dtoj = -du_old + facenorm_pm * face_vel_j;
                    if(dtoj > 0) { use_entropic_energy_equation = 0; }
                    else { if(dtoj < 0) { if(dtoj > -du_new + facenorm_pm * face_vel_j) { use_entropic_energy_equation = 0; } } }
                } else if(epsilon_threshold_entropic_eos_ratio * thermal_order_i < thermal_order_j) {
                    double dtoi = +du_old - facenorm_pm * face_vel_i;
                    if(dtoi > 0) { use_entropic_energy_equation = 0; }
                    else { if(dtoi < 0) { if(dtoi > +du_new - facenorm_pm * face_vel_i) { use_entropic_energy_equation = 0; } } }
                } else {
                    double dtoj = -du_old + facenorm_pm * face_vel_j;
                    double dtoi = +du_old - facenorm_pm * face_vel_i;
                    if(dtoj < 0) { if(dtoj > -du_new + facenorm_pm * face_vel_j) { use_entropic_energy_equation = 0; } }
                    if(dtoi < 0) { if(dtoi > +du_new - facenorm_pm * face_vel_i) { use_entropic_energy_equation = 0; } }
                }
            }
            if(cnum2 >= cnumcrit2) { use_entropic_energy_equation = 1; }
            if(use_entropic_energy_equation) { Fluxes.p += du_new - du_old; }
        }
    }
#endif

#if defined(OUTPUT_SHOCK_MACH_NUMBER)
    {
        double dv_face_phys = face_vel_i - face_vel_j;
        if(dv_face_phys < 0 && Riemann_out.P_M > 0) {
            double cf_a3inv_fac = (All.ComovingIntegrationOn) ? All.cf_a3inv : 1.0;
            double P_L_phys = Riemann_vec.L.p * cf_a3inv_fac;
            double P_R_phys = Riemann_vec.R.p * cf_a3inv_fac;
            if(P_L_phys > 0 && P_R_phys > 0) {
                int upstream_is_L = (P_L_phys <= P_R_phys);
                double P_up   = upstream_is_L ? P_L_phys : P_R_phys;
                double cs_up  = upstream_is_L ? kernel.sound_j : kernel.sound_i;
                double rho_up = upstream_is_L ? Riemann_vec.L.rho : Riemann_vec.R.rho;
                if(cs_up > 0 && rho_up > 0) {
                    double pjump = Riemann_out.P_M / P_up;
                    if(pjump > 1.05) {
                        double gamma_eos = cs_up * cs_up * rho_up * cf_a3inv_fac / P_up;
                        gamma_eos = DMAX(1.001, DMIN(gamma_eos, 5./3. + 0.01));
                        double mach2_RH = ((gamma_eos + 1.0) * pjump + (gamma_eos - 1.0)) / (2.0 * gamma_eos);
                        double mach_RH = (mach2_RH > 1.0) ? sqrt(mach2_RH) : 1.0;
                        if(mach_RH > 1.0) {
                            if(mach_RH > out.MaxShockMachNumber) { out.MaxShockMachNumber = (MyFloat)mach_RH; }
                        }
                    }
                }
            }
        }
    }
#endif
#else
    /* HYDRO_SPH path: handled by hydro_core_sph_functions.h; this function is a no-op. */
    (void)local; (void)j; (void)P; (void)CellP;
    (void)VelPred_j; (void)ParticleVel_j; (void)BPred_j; (void)PhiPred_j;
    (void)kernel; (void)rinv; (void)r2; (void)V_i; (void)V_j;
    (void)Particle_Size_i; (void)Particle_Size_j; (void)cnumcrit2;
    (void)fac_magnetic_pressure; (void)tensile_correction_factor;
    (void)epsilon_entropic_eos_big; (void)epsilon_entropic_eos_small;
    (void)CosmicRayPressure_j; (void)Face_Area_Vec; (void)Face_Area_Norm;
    (void)face_vel_i; (void)face_vel_j; (void)face_area_dot_vel;
    (void)mdot_estimated; (void)Riemann_vec; (void)Riemann_out; (void)Fluxes; (void)out; (void)substep_mode;
    (void)cooling_face_in;
#endif /* !HYDRO_SPH */
}

#endif /* HYDRO_CORE_MESHLESS_FUNCTIONS_H */
