/* cbe_integrator_flux_functions.h -- per-face CBE (Collisionless Boltzmann
 * Equation) flux computation with an adaptive-gravity geometry adapter.
 *
 * Body guarded
 * by CBE_INTEGRATOR so the caller (ags_rkern.cc AGSForce_evaluate) can invoke
 * unconditionally. Pure i-accumulation into the caller out struct; the only
 * shared-memory writes are the optional P[j].wakeup flag, which is returned
 * as a boolean out in CbeFluxResult and applied atomically by the caller.
 *
 * The face core receives physical flux-frame moments and geometry, and writes
 * directly into caller-owned accumulators.
 *
 * Requires allvars.h / proto.h and sidm/cbe_integrator.h forward decls
 * (for cbe_flux_tophat_vacuum and get_particle_volume_ags).
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#ifndef CBE_INTEGRATOR_FLUX_FUNCTIONS_H
#define CBE_INTEGRATOR_FLUX_FUNCTIONS_H

#include "../gravity/ags_functions.h"
#include "cbe_integrator_functions.h"
#ifdef CBE_INTEGRATOR_DUST
#include "../solids/grain_helper_functions.h"
#endif
#include "../core/predict_functions.h"   /* Get_Particle_Expected_Area — geometric face-area cap */

struct CbeFluxResult {
    int set_wakeup_j;  /* 1 if P[j].wakeup should be set to -1 */
};

#ifdef CBE_INTEGRATOR
struct CbeFaceGeometry {
    double Face_Area_Vec[3];
    double Face_Area_Norm;
    double A_hat[3];
    double dp[3];
    double psi_i, psi_j;
    double v_face_phys[3];
    double h_i, h_j;
    double V_i, V_j;
    CbeFaceMotionPolicy motion_policy;
    double collision_sigma_over_mass;
};

struct CbeFaceReconstruction {
    const double (*grad_i)[CBE_INTEGRATOR_NMOMENTS][3];
    const double (*grad_j)[CBE_INTEGRATOR_NMOMENTS][3];
    double prev_rho_grad_i[CBE_INTEGRATOR_NBASIS][3];
    double prev_rho_grad_j[CBE_INTEGRATOR_NBASIS][3];
};

struct CbeFaceFluxOut {
    double (*moments_dt)[CBE_INTEGRATOR_NMOMENTS];
    double (*out_rate_dt)[CBE_INTEGRATOR_NMOMENTS];
    double *out_mass_dt;
    double *max_vsig;
    const double *neighbor_max_vsig;
    int neighbor_is_active;
    int set_wakeup_j;
    double *face_residual_max;
    double *face_residual_sum;
    long long *bracket_fail_count;
    long long *recon_rho_clamp_count;
    long long *recon_S_clamp_count;
    long long *pairing_free_slot_count;
    long long *grad_nonfinite_count;
};

KOKKOS_INLINE_FUNCTION
void cbe_evaluate_face_core(
    const double Q_i[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS],
    const double Q_j[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS],
    const CbeFaceReconstruction &recon,
    const CbeFaceGeometry &face,
    CbeFaceFluxOut &out)
{
    const double *Face_Area_Vec = face.Face_Area_Vec;
    const double Face_Area_Norm = face.Face_Area_Norm;
    const double *A_hat = face.A_hat;
    if(!(Face_Area_Norm > 0)) return;
    double outward_mass_flux = 0;

    /* Face reconstruction. With CBE_INTEGRATOR_WITHGRADIENTS on, the
     * persistent gradient row written by CBEGrad_gradient_calc is read for
     * each side and the MFM face state is built as
     *     Q_face_i[m][k] = Q_i[m][k] - psi_i * grad_Q_i[m][k] . kernel.dp
     *     Q_face_j[m][k] = Q_j[m][k] + psi_j * grad_Q_j[m][k] . kernel.dp
     * with psi_i = h_j / (h_i+h_j) = MFM FACE POSITION weight (NOT a flux
     * share). grad_i is read from local.Gradients_CBE_basis_moments
     * (by-value snapshot in AgsForceSpec::load_active, Mode-B-safe);
     * grad_j is read directly from
     * P[j].Gradients_CBE_basis_moments (standard P[] ghost transport
     * carries the field onto ghost slots).
     *
     * WITHGRADIENTS off → fall through to Qface = Q (cell-centered). */
    double Qface_i[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS];
    double Qface_j[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS];
#if defined(CBE_INTEGRATOR_WITHGRADIENTS)
    {
        const double psi_i_denom = face.h_i + face.h_j;
        long long local_nonfinite_count = 0;
        /* AGSForce's pair-overlap filter guarantees both h_i and h_j > 0
         * for any pair reaching this point — psi_i_denom > 0 is structural.
         * This is device code, so we cannot endrun; defense-in-depth is to
         * (a) fall back to first-order Qface = Q rather than NaN the face
         * state, and (b) bump local_nonfinite_count by NBASIS*NMOMENTS so
         * the event is observable when diagnostics are enabled (a clean
         * pair contributes 0; a denom-bad pair contributes the full row).
         *
         * Primitive-gradient swap: face reconstruction round-trips
         * through primitives. Per basis m
         * and per side X ∈ {i, j}:
         *   if Q_X[m][0] > cbe_rho_active_floor():
         *       prim_X = cbe_moments_to_primitives_row(Q_X[m])
         *       prim_face[k] = prim_X[k] ∓ psi_X * (grad_X[m][k] · dp)
         *       Qface_X[m]   = cbe_primitives_to_moments_row(prim_face)
         *   else:
         *       Qface_X[m]   = Q_X[m]                     // first-order MOMENT
         * The scratch-row bypass avoids dividing by sub-floor density when
         * deriving primitives (which would produce NaN/Inf or noisy
         * v=p/ρ and S=T/ρ−vv); for that basis on that side the face state
         * stays at cell-centered moments. Non-finite per-slot gi_dp/gj_dp
         * is replaced by 0 and tallied; the round-trip then degrades to
         * first-order primitive for that slot only, second-order on the
         * other slots — strictly better than dropping the whole basis. */
        if(psi_i_denom > 0) {
            const double psi_i = face.psi_i;
            const double psi_j = face.psi_j;
            const double dp[3] = { face.dp[0], face.dp[1], face.dp[2] };
            const double rho_floor = cbe_rho_active_floor();
            for(int m = 0; m < CBE_INTEGRATOR_NBASIS; m++) {
                /* i-side */
                if(Q_i[m][0] > rho_floor) {
                    double prim_i_row[CBE_INTEGRATOR_NMOMENTS];
                    double prim_face_i[CBE_INTEGRATOR_NMOMENTS];
                    cbe_moments_to_primitives_row(Q_i[m], prim_i_row);
                    for(int k = 0; k < CBE_INTEGRATOR_NMOMENTS; k++) {
                        const double gi_dp =
                              recon.grad_i[m][k][0]*dp[0]
                            + recon.grad_i[m][k][1]*dp[1]
                            + recon.grad_i[m][k][2]*dp[2];
                        const bool   finite_i = isfinite(gi_dp);
                        if(!finite_i) ++local_nonfinite_count;
                        const double gi_safe  = finite_i ? gi_dp : 0.0;
                        prim_face_i[k] = prim_i_row[k] - psi_i * gi_safe;
                    }
                    cbe_primitives_to_moments_row(prim_face_i, Qface_i[m]);
                } else {
                    for(int k = 0; k < CBE_INTEGRATOR_NMOMENTS; k++) {
                        Qface_i[m][k] = Q_i[m][k];
                    }
                }
                /* j-side */
                if(Q_j[m][0] > rho_floor) {
                    double prim_j_row[CBE_INTEGRATOR_NMOMENTS];
                    double prim_face_j[CBE_INTEGRATOR_NMOMENTS];
                    cbe_moments_to_primitives_row(Q_j[m], prim_j_row);
                    for(int k = 0; k < CBE_INTEGRATOR_NMOMENTS; k++) {
                        const double gj_dp =
                              recon.grad_j[m][k][0]*dp[0]
                            + recon.grad_j[m][k][1]*dp[1]
                            + recon.grad_j[m][k][2]*dp[2];
                        const bool   finite_j = isfinite(gj_dp);
                        if(!finite_j) ++local_nonfinite_count;
                        const double gj_safe  = finite_j ? gj_dp : 0.0;
                        prim_face_j[k] = prim_j_row[k] + psi_j * gj_safe;
                    }
                    cbe_primitives_to_moments_row(prim_face_j, Qface_j[m]);
                } else {
                    for(int k = 0; k < CBE_INTEGRATOR_NMOMENTS; k++) {
                        Qface_j[m][k] = Q_j[m][k];
                    }
                }
            }
        } else {
            /* Denom <= 0 — should be unreachable. Surface the event by
             * tallying a full row of non-finite contributions, then fall
             * back to first-order Qface so downstream code does not see
             * NaN. */
            local_nonfinite_count = (long long)CBE_INTEGRATOR_NBASIS
                                  * (long long)CBE_INTEGRATOR_NMOMENTS;
            for(int m = 0; m < CBE_INTEGRATOR_NBASIS; m++) {
                for(int k = 0; k < CBE_INTEGRATOR_NMOMENTS; k++) {
                    Qface_i[m][k] = Q_i[m][k];
                    Qface_j[m][k] = Q_j[m][k];
                }
            }
        }
        /* Tally non-finite events into the diagnostic counter — gated on
         * the diagnostic block (same nesting as the field itself in
         * AgsForceOut). When the diagnostic block is off but WITHGRADIENTS
         * is on, the count is computed but discarded. */
#if defined(OUTPUT_ADDITIONAL_RUNINFO) || defined(CBE_INTEGRATOR_OUTPUT_MOREINFO)
        if(out.grad_nonfinite_count) *out.grad_nonfinite_count += local_nonfinite_count;
#else
        (void)local_nonfinite_count;
#endif
    }
#else
    /* Q_face = Q (cell-centered) when CBE_INTEGRATOR_WITHGRADIENTS is off. */
    for(int m=0; m<CBE_INTEGRATOR_NBASIS; m++) {
        for(int k=0; k<CBE_INTEGRATOR_NMOMENTS; k++) {
            Qface_i[m][k] = Q_i[m][k];
            Qface_j[m][k] = Q_j[m][k];
        }
    }
#endif
    /* Density clamp + counter (rho slot, all NMOMENTS). Face-state SPD
     * repair on the stress block of each rho-active basis row (NMOMENTS>=10
     * only) via cbe_spd_repair_S3x3 inside cbe_clamp_face_Q. Counters feed
     * AgsForceOut.cbe_recon_rho_clamp_count and cbe_recon_S_clamp_count. */
#if defined(OUTPUT_ADDITIONAL_RUNINFO) || defined(CBE_INTEGRATOR_OUTPUT_MOREINFO)
    cbe_clamp_face_Q(Qface_i, out.recon_rho_clamp_count, out.recon_S_clamp_count);
    cbe_clamp_face_Q(Qface_j, out.recon_rho_clamp_count, out.recon_S_clamp_count);
#else
    cbe_clamp_face_Q(Qface_i, (long long*)0, (long long*)0);
    cbe_clamp_face_Q(Qface_j, (long long*)0, (long long*)0);
#endif

    /* Guarded per-basis face-normal state: K = density,
     * v_alpha_n = v . Ahat, c_x = HLLC normal stress speed. The helper
     * returns all three as zero for any basis clamped inactive, so the
     * residual / cost-matrix / flux loop all naturally skip those bases. */
    double v_alpha_n_i[CBE_INTEGRATOR_NBASIS], v_alpha_n_j[CBE_INTEGRATOR_NBASIS];
    double K_i[CBE_INTEGRATOR_NBASIS],         K_j[CBE_INTEGRATOR_NBASIS];
    double c_x_i[CBE_INTEGRATOR_NBASIS],       c_x_j[CBE_INTEGRATOR_NBASIS];
    /* shp = arm-native face-shape skew param (0 unless HEATFLUX), oriented per
     * side: the i-side outward normal is +A_hat, the j-side is -A_hat, and the
     * shape skew is odd under normal reflection (n_sign = +1 / -1 below). meff
     * floor fraction = CBEMassEffFloor (freezes skew for near-empty bases). */
    double shp_i[CBE_INTEGRATOR_NBASIS],       shp_j[CBE_INTEGRATOR_NBASIS];
#if defined(CBE_INTEGRATOR_HEATFLUX)
    const double cbe_meff_frac = All.CBEMassEffFloor;
#else
    const double cbe_meff_frac = 0.0;
#endif
    cbe_face_K_and_vn_from_Q(Qface_i, A_hat, K_i, v_alpha_n_i, c_x_i, shp_i, +1.0, cbe_meff_frac);
    cbe_face_K_and_vn_from_Q(Qface_j, A_hat, K_j, v_alpha_n_j, c_x_j, shp_j, -1.0, cbe_meff_frac);
    double meff_floor_i = 0.0, meff_floor_j = 0.0;
    if(cbe_meff_frac > 0.0) {
        double msum_i = 0.0, msum_j = 0.0;
        for(int m = 0; m < CBE_INTEGRATOR_NBASIS; m++) {
            if(K_i[m] > 0.0) msum_i += K_i[m];
            if(K_j[m] > 0.0) msum_j += K_j[m];
        }
        meff_floor_i = cbe_meff_frac * msum_i;
        meff_floor_j = cbe_meff_frac * msum_j;
    }

    int any_active = 0;
    for(int m = 0; m < CBE_INTEGRATOR_NBASIS; m++)
        if(K_i[m] > 0 || K_j[m] > 0) any_active = 1;
    if(!any_active) return;

    const double v_F_guess = face.v_face_phys[0]*A_hat[0]
                           + face.v_face_phys[1]*A_hat[1]
                           + face.v_face_phys[2]*A_hat[2];
    int bracket_ok = 1;
    double v_F_normal = v_F_guess;
    if(face.motion_policy == CBE_FACE_VEL_ROOT_SOLVE_ZERO_MASS) {

    /* Dispersion-based bracket pad. Uses trace(raw R)/m via
     * (Qface[m][4]+[5]+[6])/Qface[m][0] -- this is trace(raw R), NOT
     * trace(central S), but the bracket pad is a heuristic upper bound on
     * the wave-speed range so over-inclusion of the bulk-KE piece is
     * conservative-safe (wider bracket only). Computed on active-dim via
     * cbe_basis_T_trace_active so 1D/2D builds get the same heuristic on
     * only their physical (active) diagonals. */
    double pad = 0;
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
    for(int m=0; m<CBE_INTEGRATOR_NBASIS; m++) {
        if(Qface_i[m][0] > MIN_REAL_NUMBER) {
            double trR_i = cbe_basis_T_trace_active(Qface_i[m], 1.0 / Qface_i[m][0]);
            double sig_i = sqrt(DMAX(trR_i, 0.0));
            if(sig_i > pad) pad = sig_i;
        }
        if(Qface_j[m][0] > MIN_REAL_NUMBER) {
            double trR_j = cbe_basis_T_trace_active(Qface_j[m], 1.0 / Qface_j[m][0]);
            double sig_j = sqrt(DMAX(trR_j, 0.0));
            if(sig_j > pad) pad = sig_j;
        }
    }
#endif
    /* NMOMENTS=4 (or NMOMENTS>4 with all-zero S) pad floor: small fraction
     * of the velocity spread so the bracket has nonzero width even when
     * basis velocities coincide. */
    {
        double v_spread = 0;
        for(int m=0; m<CBE_INTEGRATOR_NBASIS; m++) {
            v_spread = DMAX(v_spread, fabs(v_alpha_n_i[m]));
            v_spread = DMAX(v_spread, fabs(v_alpha_n_j[m]));
        }
        double floor_pad = 1.0e-8 * v_spread + MIN_REAL_NUMBER;
        if(pad < floor_pad) pad = floor_pad;
    }

    /* Bracket from min/max basis normal velocities (both sides, ACTIVE
     * bases only -- K==0 rows have v_n=0 by construction and would
     * artificially squeeze the bracket toward 0). Padded by the dispersion
     * scale above. */
    double v_F_lo = MAX_REAL_NUMBER, v_F_hi = -MAX_REAL_NUMBER;
    for(int m=0; m<CBE_INTEGRATOR_NBASIS; m++) {
        if(K_i[m] > 0) {
            if(v_alpha_n_i[m] < v_F_lo) v_F_lo = v_alpha_n_i[m];
            if(v_alpha_n_i[m] > v_F_hi) v_F_hi = v_alpha_n_i[m];
        }
        if(K_j[m] > 0) {
            if(v_alpha_n_j[m] < v_F_lo) v_F_lo = v_alpha_n_j[m];
            if(v_alpha_n_j[m] > v_F_hi) v_F_hi = v_alpha_n_j[m];
        }
    }
    v_F_lo -= pad; v_F_hi += pad;

    /* Bulk-weighted normal velocity as a root-find fallback (used by
     * cbe_face_solve_v_F_normal only when bisection fails to bracket).
     * Theta active set at vface_guess can be empty; in that case use
     * vface_guess as the fallback carrier. Tangential bulk components
     * are NOT needed for cbe_flux_tophat_vacuum (no SM-dispersion term
     * consumes them); the final flux function only reads vface . n_hat,
     * which equals v_F_normal under the vface = v_F_normal * A_hat
     * construction below. The full bulk vector is retained here as raw
     * material for the analytic fallback. */
    double vface_bulk[3] = {0};
    double v_wt_sum = 0;
    for(int m=0; m<CBE_INTEGRATOR_NBASIS; m++) {
        if(K_i[m] > 0 && v_alpha_n_i[m] - v_F_guess > 0) {
            double w = K_i[m]; v_wt_sum += w;
            double inv_Q0 = 1.0 / Qface_i[m][0];
            /* Always-3-vector momentum read via helper. 1D builds get k>=NUMDIMS=0.
             * The downstream A_hat dot product picks up only v_x; vface_bulk[1..2]
             * stay zero (consistent with A_hat[1..2]=0 in 1D). */
            for(int k=0; k<3; k++) vface_bulk[k] += w * cbe_basis_p_r(Qface_i[m], k) * inv_Q0;
        }
        if(K_j[m] > 0 && v_alpha_n_j[m] - v_F_guess < 0) {
            double w = K_j[m]; v_wt_sum += w;
            double inv_Q0 = 1.0 / Qface_j[m][0];
            for(int k=0; k<3; k++) vface_bulk[k] += w * cbe_basis_p_r(Qface_j[m], k) * inv_Q0;
        }
    }
    double vbulk_dot_Ahat;
    if((v_wt_sum > MIN_REAL_NUMBER) && (v_wt_sum < MAX_REAL_NUMBER)) {
        double inv_wt = 1.0 / v_wt_sum;
        vbulk_dot_Ahat = (vface_bulk[0]*A_hat[0] + vface_bulk[1]*A_hat[1] + vface_bulk[2]*A_hat[2]) * inv_wt;
    } else {
        vbulk_dot_Ahat = v_F_guess;
    }

    /* Root-find face-normal v_F on the mass-flux residual: bisection in
     * v_F_n until basis-summed F_m across both
     * sides vanishes. K=0 rows contribute 0 to the residual, so the root
     * depends only on the active-basis set. Fallback on bracket failure is
     * vbulk_dot_Ahat (bulk-weighted normal velocity over the active set,
     * i.e. the paper's analytic strict-an form). */
    v_F_normal = cbe_face_solve_v_F_normal(
        v_alpha_n_i, v_alpha_n_j, K_i, K_j, c_x_i, c_x_j, shp_i, shp_j,
        v_F_lo, v_F_hi, vbulk_dot_Ahat, &bracket_ok);
    }

    /* Face velocity for the flux call: pure normal component along the
     * canonical face unit normal A_hat. cbe_flux_tophat_vacuum reads only
     * vface . n_out (n_out = +A_hat for i-side, -A_hat for j-side), so the
     * tangential component cancels exactly; passing it as zero is clean. */
    double vface[3] = { v_F_normal * A_hat[0],
                        v_F_normal * A_hat[1],
                        v_F_normal * A_hat[2] };
    if(face.motion_policy == CBE_FACE_VEL_PRESCRIBED) {
        vface[0] = face.v_face_phys[0];
        vface[1] = face.v_face_phys[1];
        vface[2] = face.v_face_phys[2];
    }

    /* DO NOT externally gate flux participation by (v_alpha_n − v_F) > 0
     * (cold-limit θ gate). The one-sided vacuum solver itself returns zero
     * flux only for a sufficiently receding basis (u_out ≤ −c_x for the
     * top-hat, exponentially suppressed tail for the Gaussian) — so the
     * participation condition is IMPLICIT in the flux solver, and the external
     * cold-limit θ gate is too strict in the warm regime: a weakly-receding
     * basis (nonzero outgoing flux from thermal dispersion) is suppressed
     * unphysically by the old gate. Inactive K=0 basis rows
     * are still skipped (no thermal channel; trivially zero flux). */

    /* Basis-pair matching via shared helper. Selectors:
     * CBE_COST_TRACE_W2 cost + CBE_PAIRING_USE_FREE_SLOT=1 with the two-cost
     * free-slot gate (see cbe_apply_fs_gate in cbe_integrator_functions.h). The
     * free-slot fire-count is accumulated per face into a local int (bound:
     * 2*NBASIS<=16 per face) gated by the diagnostic compile flag, then
     * folded into out.cbe_pairing_free_slot_count for the standard
     * merge/compare/writeback channel that feeds cbe_diagnostics.txt. */
    int matching_basis_j_for_basis_in_i[CBE_INTEGRATOR_NBASIS];
    int matching_basis_i_for_basis_in_j[CBE_INTEGRATOR_NBASIS];
    double vsig = 0;
    /* Stale-gradient reconstructed face densities (mass slot) for the
     * density-continuity matching cost. NULL when gradients are not compiled
     * in -> base velocity/trace cost. vF = face-normal velocity. */
    const double *crho_pa = (const double*)0; const double *crho_pb = (const double*)0;
#if defined(CBE_INTEGRATOR_WITHGRADIENTS)
    double crho_rho_fi[CBE_INTEGRATOR_NBASIS], crho_rho_fj[CBE_INTEGRATOR_NBASIS];
    {
        double psi_i = face.psi_i, psi_j = face.psi_j;
        for(int m=0; m<CBE_INTEGRATOR_NBASIS; m++) {
            double gi = recon.prev_rho_grad_i[m][0]*face.dp[0]
                      + recon.prev_rho_grad_i[m][1]*face.dp[1]
                      + recon.prev_rho_grad_i[m][2]*face.dp[2];
            double gj = recon.prev_rho_grad_j[m][0]*face.dp[0]
                      + recon.prev_rho_grad_j[m][1]*face.dp[1]
                      + recon.prev_rho_grad_j[m][2]*face.dp[2];
            crho_rho_fi[m] = Q_i[m][0] - psi_i*gi;
            crho_rho_fj[m] = Q_j[m][0] + psi_j*gj;
        }
        crho_pa = crho_rho_fi; crho_pb = crho_rho_fj;
    }
#endif
#if defined(OUTPUT_ADDITIONAL_RUNINFO) || defined(CBE_INTEGRATOR_OUTPUT_MOREINFO)
    int free_slot_fired_this_face = 0;
    cbe_build_pair_matching(Qface_i, Qface_j,
                            matching_basis_j_for_basis_in_i,
                            matching_basis_i_for_basis_in_j,
                            &free_slot_fired_this_face,
                            crho_pa, crho_pb, vface);
    if(out.pairing_free_slot_count)
        *out.pairing_free_slot_count += (long long)free_slot_fired_this_face;
#else
    cbe_build_pair_matching(Qface_i, Qface_j,
                            matching_basis_j_for_basis_in_i,
                            matching_basis_i_for_basis_in_j,
                            /*free_slot_fired_count_inout=*/NULL,
                            crho_pa, crho_pb, vface);
#endif

    /* Flux loop. Sign convention is explicit at the call site:
     *   i-side call passes Area_outward = +Face_Area_Vec (i is upwind on
     *     the +A_hat side; F is outflow from i; i LOSES it -> "-= flux").
     *   j-side call passes Area_outward = -Face_Area_Vec (j is upwind on
     *     the -A_hat side; F is outflow from j into i's basis i_m; i
     *     GAINS it -> "+= flux").
     * The HLLC vacuum flux solver branches on the SOURCE-side outward
     * normal velocity u_out; passing the correct Area_outward per side is
     * load-bearing for correctness (silently mis-orienting Area_outward
     * inverts the physics). */
    const double Area_i_out[3] = {  Face_Area_Vec[0],  Face_Area_Vec[1],  Face_Area_Vec[2] };
    const double Area_j_out[3] = { -Face_Area_Vec[0], -Face_Area_Vec[1], -Face_Area_Vec[2] };
    /* matching_basis_j_for_basis_in_i[] is populated by cbe_build_pair_matching
     * for symmetry but is not consumed locally: matched-pair coupling
     * for the i-side deposit happens via Q_face reconstruction reading the
     * matched j-basis through the gradient stencil, NOT through a per-pair
     * flux-call neighbor argument. The j-side outflow path needs i_m to
     * deposit gain into i's basis i_m. This is the architected Q-cell/Q-face
     * pairing split (gradient + limiter match on Q_cell; flux matches on
     * Q_face), both via the same shared cost function and assignment rule. */
    (void)matching_basis_j_for_basis_in_i;

    /* Collisional Riemann term (gated by CBE_INTEGRATOR_COLLISIONS; further no-op
     * when CBECollisionCrossSection==0 -> w_c=1, Gc=0, so the vacuum deposits
     * below are unchanged). Blends the collisionless per-basis vacuum flux with a
     * cell-level fluid HLLC flux by the mean-free-path weight
     * w_c = exp(-Delta_x rho sigma/mu): collisionless (w_c->1) is the pure vacuum
     * flux; strongly collisional (w_c->0) recovers an MFM-like state (mass flux
     * ->0, pressure/PdV exchange via P*). Cell-bulk states are summed from the
     * face-reconstructed (physical density) Qface rows, matching the vacuum-flux
     * units; Gc is per-unit-area (x A_norm at the deposit) and distributed to each
     * basis by mass fraction. */
#ifdef CBE_INTEGRATOR_COLLISIONS
    double w_c = 1.0;
    double Gc[CBE_INTEGRATOR_NMOMENTS]; for(int k=0;k<CBE_INTEGRATOR_NMOMENTS;k++) Gc[k]=0.0;
    double rho_i_cell = 0.0, rho_j_cell = 0.0;
#if defined(CBE_INTEGRATOR_HEATFLUX)
    double H_NS[3][3]={{0,0,0},{0,0,0},{0,0,0}}, Q_NS[3]={0,0,0};
#endif
    if(face.collision_sigma_over_mass > 0) {
        double pi[3]={0,0,0}, pj[3]={0,0,0}, Ti[3][3]={{0,0,0},{0,0,0},{0,0,0}}, Tj[3][3]={{0,0,0},{0,0,0},{0,0,0}};
        for(int m=0;m<CBE_INTEGRATOR_NBASIS;m++) {
            if(Qface_i[m][0]>0) { rho_i_cell+=Qface_i[m][0];
                for(int k=0;k<NUMDIMS;k++) pi[k]+=cbe_basis_p_r(Qface_i[m],k);
                for(int a=0;a<NUMDIMS;a++) for(int b=a;b<NUMDIMS;b++){double t=cbe_basis_T_r(Qface_i[m],a,b); Ti[a][b]+=t; if(a!=b)Ti[b][a]+=t;} }
            if(Qface_j[m][0]>0) { rho_j_cell+=Qface_j[m][0];
                for(int k=0;k<NUMDIMS;k++) pj[k]+=cbe_basis_p_r(Qface_j[m],k);
                for(int a=0;a<NUMDIMS;a++) for(int b=a;b<NUMDIMS;b++){double t=cbe_basis_T_r(Qface_j[m],a,b); Tj[a][b]+=t; if(a!=b)Tj[b][a]+=t;} }
        }
        if(rho_i_cell>0 && rho_j_cell>0) {
            const double inv_i=1.0/rho_i_cell, inv_j=1.0/rho_j_cell;
            double vi[3]={0,0,0}, vj[3]={0,0,0};
            for(int k=0;k<NUMDIMS;k++){ vi[k]=pi[k]*inv_i; vj[k]=pj[k]*inv_j; }
            double nSn_i=0,nSn_j=0,tr_i=0,tr_j=0;
            for(int a=0;a<NUMDIMS;a++) for(int b=0;b<NUMDIMS;b++) {
                const double Si=Ti[a][b]*inv_i - vi[a]*vi[b];
                const double Sj=Tj[a][b]*inv_j - vj[a]*vj[b];
                nSn_i += A_hat[a]*Si*A_hat[b]; nSn_j += A_hat[a]*Sj*A_hat[b];
                if(a==b){ tr_i+=Si; tr_j+=Sj; }
            }
            const double P_i = rho_i_cell*tr_i/(double)NUMDIMS, P_j = rho_j_cell*tr_j/(double)NUMDIMS;
            const double c_i = (nSn_i>0)?sqrt(CBE_SIGNAL_GAMMA_EFF*nSn_i):0.0;
            const double c_j = (nSn_j>0)?sqrt(CBE_SIGNAL_GAMMA_EFF*nSn_j):0.0;
            const double vn_i = (vi[0]*A_hat[0]+vi[1]*A_hat[1]+vi[2]*A_hat[2]) - v_F_normal;
            const double vn_j = (vj[0]*A_hat[0]+vj[1]*A_hat[1]+vj[2]*A_hat[2]) - v_F_normal;
            cbe_flux_collisional_hllc(rho_i_cell,vn_i,vi,P_i,c_i, rho_j_cell,vn_j,vj,P_j,c_j,
                                      v_F_normal, A_hat, face.motion_policy, Gc);
            double dx2=0; for(int k=0;k<3;k++) dx2+=face.dp[k]*face.dp[k];
            const double dx_phys = sqrt(dx2)*All.cf_atime;
            const double rho_avg = 0.5*(rho_i_cell+rho_j_cell);
            w_c = exp(-dx_phys * rho_avg * face.collision_sigma_over_mass);
#if defined(CBE_INTEGRATOR_HEATFLUX)
            if(dx_phys>MIN_REAL_NUMBER&&rho_avg>MIN_REAL_NUMBER) {
                double rci=0,rcj=0,pci[3]={0,0,0},pcj[3]={0,0,0},tci=0,tcj=0;
                for(int m=0;m<CBE_INTEGRATOR_NBASIS;m++) {
                    if(Q_i[m][0]>0) { rci+=Q_i[m][0]; for(int k=0;k<NUMDIMS;k++){pci[k]+=cbe_basis_p_r(Q_i[m],k); tci+=cbe_basis_T_r(Q_i[m],k,k);} }
                    if(Q_j[m][0]>0) { rcj+=Q_j[m][0]; for(int k=0;k<NUMDIMS;k++){pcj[k]+=cbe_basis_p_r(Q_j[m],k); tcj+=cbe_basis_T_r(Q_j[m],k,k);} }
                }
                double theta_ci=tr_i/(double)NUMDIMS, theta_cj=tr_j/(double)NUMDIMS;
                if(rci>MIN_REAL_NUMBER) { double v2=0; for(int k=0;k<NUMDIMS;k++){double vk=pci[k]/rci; v2+=vk*vk;} theta_ci=DMAX(0.0,(tci/rci-v2)/(double)NUMDIMS); }
                if(rcj>MIN_REAL_NUMBER) { double v2=0; for(int k=0;k<NUMDIMS;k++){double vk=pcj[k]/rcj; v2+=vk*vk;} theta_cj=DMAX(0.0,(tcj/rcj-v2)/(double)NUMDIMS); }
                const double theta_face=DMAX(0.0,0.5*(theta_ci+theta_cj));
                const double sigma_face=sqrt(theta_face);
                const double nu_coll=rho_avg*face.collision_sigma_over_mass*4.0*sigma_face/1.7724538509055159;
                if(nu_coll>MIN_REAL_NUMBER) {
                    const double P_face=0.5*(P_i+P_j),tau_coll=1.0/nu_coll;
                    const double kappa=0.5*((double)NUMDIMS+2.0)*P_face*tau_coll;
                    const double dx_dot_n=-(face.dp[0]*A_hat[0]+face.dp[1]*A_hat[1]+face.dp[2]*A_hat[2])*All.cf_atime;
                    double jn=-kappa*(theta_cj-theta_ci)*dx_dot_n/(dx_phys*dx_phys);
                    const double jmax=0.5*rho_avg*sigma_face*sigma_face*sigma_face;
                    jn=DMAX(-jmax,DMIN(jmax,jn));
                    for(int a=0;a<NUMDIMS;a++)for(int b=a;b<NUMDIMS;b++) {
                        const double delta=(a==b)?1.0:0.0;
                        H_NS[a][b]=2.0*jn*(delta+2.0*A_hat[a]*A_hat[b])/((double)NUMDIMS+2.0);
                        if(a!=b) H_NS[b][a]=H_NS[a][b];
                    }
                    double trH=0.0; for(int a=0;a<NUMDIMS;a++) trH+=H_NS[a][a];
                    for(int a=0;a<NUMDIMS;a++) {
                        const double vf_a=0.5*(vi[a]+vj[a]);
                        double Hb=0.0; for(int b=0;b<NUMDIMS;b++) Hb+=H_NS[a][b]*(0.5*(vi[b]+vj[b]));
                        Q_NS[a]=2.0*Hb+vf_a*trH;
                    }
                }
            }
#endif
        }
    }
#endif
    /* AGS_vsig gating: call the flux solver for every K>0 basis (no external
     * θ gate). The solver returns zero mass-flux for a sufficiently receding
     * basis (top-hat vacuum branch u_out ≤ −c_x); the participation gate is
     * implicit in the FLUX (no mass/momentum/stress crosses the face from a
     * no-outflow basis at this step). HOWEVER for the SIGNAL-SPEED estimate
     * that drives AGS_vsig and dt_cour, every rho-active basis contributes
     * its |u_out| + c_x regardless of which flux branch it sits in. A
     * `fabs(flux[0]) > 0` gate would be too restrictive: a high-S scratch
     * basis sitting in F=0 on one side, with no comparable basis on the
     * matched j-side at the same raw index, would silently miss a large
     * contribution to vsig (scratch S must never be excluded from the CBE
     * signal speed). The kinematic |u_out| + c_x IS a real causality
     * constraint on the next-step timestep: the basis can rotate into
     * F0/F1 during the next step. Only truly inactive K==0 / rho-clamped
     * rows are excluded. */
    for(int m=0; m<CBE_INTEGRATOR_NBASIS; m++) {
        const int i_m = matching_basis_i_for_basis_in_j[m];
        if(K_i[m] > 0) {
            double flux[CBE_INTEGRATOR_NMOMENTS] = {0};
            double flux_vsig_i = cbe_flux_tophat_vacuum(Qface_i[m], vface, Area_i_out, shp_i[m], flux, meff_floor_i);
            for(int k=0; k<CBE_INTEGRATOR_NMOMENTS; k++) {
#ifdef CBE_INTEGRATOR_COLLISIONS
                out.moments_dt[m][k] -= w_c * flux[k];
#else
                out.moments_dt[m][k] -= flux[k];
#endif
            }
            /* Outflow ledger for the aggregate limiter. The per-basis mass flux is
             * unconditionally >= 0 for finite rho > 0 (cbe_face_flux_scalars:
             * HLLC F0/F1/0 branches are each >= 0; Gaussian F_m = rho*(sigma_x*phi
             * + u_out*Phi) = rho * int_{w>0} w f dw >= 0). Mirroring the loss-side `-= flux[k]` deposit
             * therefore records actual outgoing flux as a negative ledger
             * value; the aggregate-limiter helper reads
             * -CBE_basis_out_rate_dt[a][0] to recover positive mass-out rate.
             * The j-side `+=` deposit below is INCOMING to particle i's basis
             * i_m (not outgoing from i) and is intentionally NOT mirrored. */
            for(int k=0; k<CBE_INTEGRATOR_NMOMENTS; k++) {
#ifdef CBE_INTEGRATOR_COLLISIONS
                if(out.out_rate_dt) out.out_rate_dt[m][k] -= w_c * flux[k];
#else
                if(out.out_rate_dt) out.out_rate_dt[m][k] -= flux[k];
#endif
            }
            if(out.out_mass_dt) {
#ifdef CBE_INTEGRATOR_COLLISIONS
                out.out_mass_dt[m] += w_c * flux[0];
#else
                out.out_mass_dt[m] += flux[0];
#endif
            }
#ifdef CBE_INTEGRATOR_COLLISIONS
            outward_mass_flux += w_c * flux[0];
#else
            outward_mass_flux += flux[0];
#endif
            vsig = DMAX(vsig, fabs(flux_vsig_i));
        }
        if(K_j[m] > 0) {
            double flux[CBE_INTEGRATOR_NMOMENTS] = {0};
            double flux_vsig_j = cbe_flux_tophat_vacuum(Qface_j[m], vface, Area_j_out, shp_j[m], flux, meff_floor_j);
            for(int k=0; k<CBE_INTEGRATOR_NMOMENTS; k++) {
#ifdef CBE_INTEGRATOR_COLLISIONS
                out.moments_dt[i_m][k] += w_c * flux[k];
#else
                out.moments_dt[i_m][k] += flux[k];
#endif
            }
            vsig = DMAX(vsig, fabs(flux_vsig_j));
        }
    }
#ifdef CBE_INTEGRATOR_COLLISIONS
    /* Collisional (fluid-HLLC) deposit onto i's bases, distributed by mass
     * fraction. Net face flux OUT of i (A_hat is the i-outward normal), same sign
     * as the vacuum outflow. Contact-following faces have zero collisional mass
     * flux; prescribed faces carry the sampled ALE mass flux.
     * Conserves pairwise: when j is primary it computes the HLLC with the reversed
     * normal (= -Gc) and deposits the equal-opposite contribution on its bases. */
    if(w_c < 1.0 && rho_i_cell > 0) {
        const double inv_rho_i = 1.0 / rho_i_cell;
        for(int m=0; m<CBE_INTEGRATOR_NBASIS; m++) {
            if(!(Qface_i[m][0] > 0)) continue;
            const double frac = Qface_i[m][0] * inv_rho_i * (1.0 - w_c) * Face_Area_Norm;
            for(int k=0; k<CBE_INTEGRATOR_NMOMENTS; k++)
                out.moments_dt[m][k] -= frac * Gc[k];
#if defined(CBE_INTEGRATOR_HEATFLUX)
            for(int a=0;a<NUMDIMS;a++)for(int b=a;b<NUMDIMS;b++)
                out.moments_dt[m][cbe_T_idx(a,b)]-=frac*H_NS[a][b];
            for(int a=0;a<NUMDIMS;a++)
                out.moments_dt[m][cbe_q_idx(a)]-=frac*Q_NS[a];
#endif
            if(out.out_mass_dt && Gc[0] > 0.0)
                out.out_mass_dt[m] += frac * Gc[0];
            if(Gc[0] > 0.0) outward_mass_flux += frac * Gc[0];
        }
    }
#endif
    vsig /= Face_Area_Norm * All.cf_atime;
    if(vsig > *out.max_vsig) { *out.max_vsig = vsig; }
    if(!out.neighbor_is_active && (All.Time > All.TimeBegin)) {
        const bool carries_mass_to_neighbor =
            face.motion_policy != CBE_FACE_VEL_PRESCRIBED || outward_mass_flux > 0;
        if(carries_mass_to_neighbor && vsig > WAKEUP * (*out.neighbor_max_vsig))
            out.set_wakeup_j = 1;
    }
#if defined(OUTPUT_ADDITIONAL_RUNINFO) || defined(CBE_INTEGRATOR_OUTPUT_MOREINFO)
    /* Diagnostic: HLLC mass-flux residual at the converged v_F_normal,
     * converted to dM/dt units by multiplying by Face_Area_Norm. */
    if(face.motion_policy == CBE_FACE_VEL_ROOT_SOLVE_ZERO_MASS) {
        double R_final = cbe_face_mass_residual_per_unit_area(
            v_F_normal, v_alpha_n_i, v_alpha_n_j, K_i, K_j, c_x_i, c_x_j, shp_i, shp_j);
        double abs_R_full = fabs(R_final) * Face_Area_Norm;
        if(out.face_residual_max && abs_R_full > *out.face_residual_max)
            *out.face_residual_max = abs_R_full;
        if(out.face_residual_sum) *out.face_residual_sum += abs_R_full;
        if(out.bracket_fail_count && !bracket_ok) *out.bracket_fail_count += 1;
    }
#endif
}
#endif /* CBE_INTEGRATOR */

template <typename LocalT, typename KernelT, typename OutT>
KOKKOS_INLINE_FUNCTION
CbeFluxResult cbe_integrator_flux_compute_pair(
    const LocalT &local,
    int j,
    struct particle_data *P,
    const KernelT &kernel,
    OutT &out,
    const int *timebin_active)
{
    CbeFluxResult result;
    result.set_wakeup_j = 0;
#ifdef CBE_INTEGRATOR_OWN_MESH
    const double V_i = local.V_i;
    const double V_j = get_particle_volume_ags_P(j, P);
    double wt_i = V_i, wt_j = V_j;
    {
        const double vmin = DMIN(V_i, V_j);
        if((vmin > 0) && ((fabs(V_i - V_j) / vmin) / NUMDIMS > 1.25)) {
            const double wt_denom = V_i * kernel.wk_i + V_j * kernel.wk_j;
            if((wt_denom > 0) && isfinite(wt_denom))
                wt_i = wt_j = V_i * V_j * (kernel.wk_i + kernel.wk_j) / wt_denom;
        }
    }

    CbeFaceGeometry face;
    face.Face_Area_Norm = 0.0;
    for(int k = 0; k < 3; k++) {
        face.Face_Area_Vec[k] =
            -(kernel.wk_i * wt_i
                  * (local.NV_T[k][0]*kernel.dp[0] + local.NV_T[k][1]*kernel.dp[1]
                     + local.NV_T[k][2]*kernel.dp[2])
              + kernel.wk_j * wt_j
                  * (P[j].NV_T[k][0]*kernel.dp[0] + P[j].NV_T[k][1]*kernel.dp[1]
                     + P[j].NV_T[k][2]*kernel.dp[2]))
            * All.cf_atime * All.cf_atime;
        face.Face_Area_Norm += face.Face_Area_Vec[k] * face.Face_Area_Vec[k];
        face.v_face_phys[k] = 0.5 * (local.Vel[k] + P[j].CBE_VelPred[k]) / All.cf_atime;
        face.dp[k] = kernel.dp[k];
    }
    face.Face_Area_Norm = sqrt(face.Face_Area_Norm);
    if(!(face.Face_Area_Norm > 0)) return result;
    {
        const double Lphys_i = pow(V_i, 1.0/NUMDIMS) * All.cf_atime;
        const double Lphys_j = pow(V_j, 1.0/NUMDIMS) * All.cf_atime;
        const double Amax = DMIN(Get_Particle_Expected_Area(Lphys_i),
                                 Get_Particle_Expected_Area(Lphys_j));
        if((Amax > 0) && isfinite(Amax) && (face.Face_Area_Norm > Amax)) {
            const double area_scale = Amax / face.Face_Area_Norm;
            face.Face_Area_Vec[0] *= area_scale;
            face.Face_Area_Vec[1] *= area_scale;
            face.Face_Area_Vec[2] *= area_scale;
            face.Face_Area_Norm = Amax;
        }
    }
    const double inv_FAN = 1.0 / face.Face_Area_Norm;
    for(int k = 0; k < 3; k++) face.A_hat[k] = face.Face_Area_Vec[k] * inv_FAN;
    face.h_i = kernel.h_i;
    face.h_j = kernel.h_j;
    const double psi_denom = face.h_i + face.h_j;
    face.psi_i = (psi_denom > 0) ? face.h_j / psi_denom : 0.5;
    face.psi_j = 1.0 - face.psi_i;
    face.V_i = V_i;
    face.V_j = V_j;
    face.motion_policy = CBE_FACE_VEL_ROOT_SOLVE_ZERO_MASS;
    face.collision_sigma_over_mass = 0;
#ifdef CBE_INTEGRATOR_COLLISIONS
    face.collision_sigma_over_mass = All.CBECollisionCrossSection;
#if defined(CBE_INTEGRATOR_DUST)
    if(IS_DUST_GRAIN(local.Type) && IS_DUST_GRAIN(P[j].Type))
        face.collision_sigma_over_mass = 0.5 *
            (grain_cross_section_per_unit_mass(local.Grain_Size, All.CBEGrainCrossSectionRenorm) +
             grain_cross_section_per_unit_mass(P[j].Grain_Size, All.CBEGrainCrossSectionRenorm));
#endif
#endif

    double Q_i[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS];
    double Q_j[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS];
    const double Vel_i_code[3] = {local.Vel[0], local.Vel[1], local.Vel[2]};
    const double Vel_j_code[3] = {P[j].CBE_VelPred[0], P[j].CBE_VelPred[1], P[j].CBE_VelPred[2]};
    cbe_build_flux_frame_Q_from_stored_moments(
        local.CBE_basis_moments, Vel_i_code, V_i, All.cf_a3inv, All.cf_atime, Q_i);
    cbe_build_flux_frame_Q_from_stored_moments(
        P[j].CBE_basis_moments_pred, Vel_j_code, V_j, All.cf_a3inv, All.cf_atime, Q_j);

    CbeFaceReconstruction recon;
    recon.grad_i = (const double (*)[CBE_INTEGRATOR_NMOMENTS][3])0;
    recon.grad_j = (const double (*)[CBE_INTEGRATOR_NMOMENTS][3])0;
#if defined(CBE_INTEGRATOR_WITHGRADIENTS)
    recon.grad_i = local.Gradients_CBE_basis_moments;
    recon.grad_j = P[j].Gradients_CBE_basis_moments;
    for(int m = 0; m < CBE_INTEGRATOR_NBASIS; m++) {
        for(int d = 0; d < 3; d++) {
            recon.prev_rho_grad_i[m][d] = local.Gradients_CBE_basis_moments_prev[m][0][d];
            recon.prev_rho_grad_j[m][d] = P[j].Gradients_CBE_basis_moments_prev[m][0][d];
        }
    }
#endif

    CbeFaceFluxOut core_out;
    core_out.moments_dt = out.CBE_basis_moments_dt;
    core_out.out_rate_dt = out.CBE_basis_out_rate_dt;
    core_out.out_mass_dt = (double*)0;
    core_out.max_vsig = &out.AGS_vsig;
    core_out.neighbor_max_vsig = &P[j].AGS_vsig;
    core_out.neighbor_is_active = timebin_active[P[j].TimeBin];
    core_out.set_wakeup_j = 0;
    core_out.face_residual_max = (double*)0;
    core_out.face_residual_sum = (double*)0;
    core_out.bracket_fail_count = (long long*)0;
    core_out.recon_rho_clamp_count = (long long*)0;
    core_out.recon_S_clamp_count = (long long*)0;
    core_out.pairing_free_slot_count = (long long*)0;
    core_out.grad_nonfinite_count = (long long*)0;
#if defined(OUTPUT_ADDITIONAL_RUNINFO) || defined(CBE_INTEGRATOR_OUTPUT_MOREINFO)
    core_out.face_residual_max = &out.cbe_face_residual_max;
    core_out.face_residual_sum = &out.cbe_face_residual_sum;
    core_out.bracket_fail_count = &out.cbe_bracket_fail_count;
    core_out.recon_rho_clamp_count = &out.cbe_recon_rho_clamp_count;
    core_out.recon_S_clamp_count = &out.cbe_recon_S_clamp_count;
    core_out.pairing_free_slot_count = &out.cbe_pairing_free_slot_count;
#if defined(CBE_INTEGRATOR_WITHGRADIENTS)
    core_out.grad_nonfinite_count = &out.cbe_grad_nonfinite_count;
#endif
#endif
    cbe_evaluate_face_core(Q_i, Q_j, recon, face, core_out);
    result.set_wakeup_j = core_out.set_wakeup_j;
#else
    (void)local; (void)j; (void)P; (void)kernel; (void)out; (void)timebin_active;
#endif
    return result;
}

#endif /* CBE_INTEGRATOR_FLUX_FUNCTIONS_H */
