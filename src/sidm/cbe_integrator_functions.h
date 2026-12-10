/* cbe_integrator_functions.h — GPU-callable CBE (Collisionless Boltzmann
 * Equation) per-basis flux + face helpers + drift-kick. Pure math with no
 * global state; called both from the CPU tree-walk path (via
 * cbe_integrator_flux_functions.h) and from the AGSForce GPU kernel as
 * KOKKOS_INLINE_FUNCTION.
 *
 * SSOT: the single per-basis flux implementation lives here as
 * cbe_flux_tophat_vacuum. There is no CPU duplicate in cbe_integrator.cc.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */

#ifndef CBE_INTEGRATOR_FUNCTIONS_H
#define CBE_INTEGRATOR_FUNCTIONS_H

#include "../declarations/allvars.h"
#include "../declarations/gpu_rng.h"

#ifndef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline
#endif

#ifdef CBE_INTEGRATOR
enum CbeFaceMotionPolicy {
    CBE_FACE_VEL_ROOT_SOLVE_ZERO_MASS = 0,
    CBE_FACE_VEL_PRESCRIBED = 1
};

/* Per-loop FNV-1a salt for the drift-kick basis-resplit RNG. Mixed into the
 * counter so the CBE drift-kick stream is independent of any other loop that
 * happens to share (Ti_Current, ID, tag). See gpu_rng.h for rationale. */
static constexpr uint64_t CBE_DRIFT_KICK_RNG_SALT = gizmo_loop_rng_salt("cbe_drift_kick");

/* SPD repair eigenvalue floor, relative to
 * trace. Applied identically in face-state Q-clamp and the
 * conservative cell-state repair (both via the SSOT helper
 * cbe_basis_row_project_central_stress_to_PSD). 1e-12 is a small relative
 * floor (well below the intended stress scale, but large enough to
 * deterministically exclude strictly-zero / negative eigenvalues from
 * downstream consumers). */
static constexpr double CBE_SPD_RELATIVE_FLOOR = 1.0e-12;

/* Tunings for the conservative cell-state
 * realizability repair. EPS_M_ABS / EPS_M_REL: empty-slot mass threshold
 * (m_thresh = max(EPS_M_ABS, EPS_M_REL * M_cell / NBASIS)). EPS_CONS:
 * FP-scale residual acceptance bound (residual norm <= EPS_CONS * cell_scale
 * after donation -> accept as roundoff; larger -> deterministic conservative
 * fallback in Step 7). */
static constexpr double CBE_REPAIR_EPS_M_ABS = 1.0e-30;
static constexpr double CBE_REPAIR_EPS_M_REL = 1.0e-12;
static constexpr double CBE_REPAIR_EPS_CONS  = 1.0e-12;

/* Aggregate per-basis outflow-budget limiter.
 * FRAC: per-basis outgoing-mass budget as fraction of m_a, capped per drift
 * call. MIN_DONOR_MASS: floor below which a basis is ineligible as a donor
 * AND as a capped-basis recipient of the (1-f)*excess "uncapped remainder"
 * (treated as floor for both ends). 0.9 leaves headroom for the nfac threshold
 * (-0.75) downstream + FP. */
static constexpr double CBE_OUTFLOW_BUDGET_FRAC           = 0.9;
static constexpr double CBE_OUTFLOW_BUDGET_MIN_DONOR_MASS = 1.0e-30;

/* Per-basis outflow-budget limiter status codes (orthogonal to the
 * cell-state repair codes). 200+ for non-error outcomes; no hard-fails / endruns --
 * donor-limited cases surface via the counter, not abort. */
enum {
    CBE_OUTBUDGET_OK              = 200,   /* nothing exceeded budget          */
    CBE_OUTBUDGET_APPLIED         = 201,   /* at least one basis capped, donors clean */
    CBE_OUTBUDGET_DONOR_LIMITED   = 202,   /* cap applied at fraction f<1; (1-f)*excess unredistributed */
    CBE_OUTBUDGET_NO_DONOR        = 203    /* no eligible donor; this basis a uncapped */
};

/* POD diagnostic counters for the outflow-budget limiter. Allocated only
 * when diagnostics are enabled (matching the cell-state repair counts gating).
 * NOT promoted to a cbe_diagnostics.txt column; accessible via the optional
 * CBE_INTEGRATOR_OUTBUDGET_VERBOSE printf path or via debugger. */
struct CbeOutflowBudgetDiag {
    long long n_capped_bases;          /* SUM: bases that hit f_out cap (status APPLIED) */
    long long n_donor_limited;         /* SUM: bisection capped fraction f < 1 (DONOR_LIMITED) */
    long long n_donor_failures;        /* SUM: NO_DONOR + DONOR_LIMITED bookkeeping */
    double    max_pre_out_frac_seen;   /* MAX: pre-cap dt*Udot_out[a][0]/m_a seen */
};


/* Moment layout, accessors, primitive conversions, and the relative<->
 * absolute frame transforms live in the dependency-free header below
 * (single source of truth; also included by the standalone frame-transform
 * unit test test/cbe_frame_transform). */
#include "cbe_moment_algebra.h"

#ifdef CBE_INTEGRATOR_DUST
#include "../solids/grain_helper_functions.h"

KOKKOS_INLINE_FUNCTION
static void cbe_dust_rodrigues(const double axis[3], double angle,
                               double rotation[3][3])
{
    const double c = cos(angle), s = sin(angle), one_c = 1.0-c;
    for(int i=0;i<3;i++) for(int j=0;j<3;j++)
        rotation[i][j] = (i==j ? c : 0.0) + one_c*axis[i]*axis[j];
    rotation[0][1] -= s*axis[2]; rotation[0][2] += s*axis[1];
    rotation[1][0] += s*axis[2]; rotation[1][2] -= s*axis[0];
    rotation[2][0] -= s*axis[1]; rotation[2][1] += s*axis[0];
}

KOKKOS_INLINE_FUNCTION
static void cbe_dust_matvec(const double matrix[3][3], const double input[3],
                            double output[3])
{
    for(int i=0;i<3;i++) {
        output[i]=0;
        for(int j=0;j<3;j++) output[i] += matrix[i][j]*input[j];
    }
}

/* moments are extensive raw moments in the absolute canonical-velocity frame
 * w=a*v_pec. gas_velocity is in the same frame; rho and sound speed are
 * physical. The returned impulse is canonical and heating is total physical
 * code energy. */
KOKKOS_INLINE_FUNCTION
void cbe_dust_drag_lorentz_basis_update(
    double moments[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS],
    double gas_velocity[3], double rho_gas_phys, double sound_speed_phys,
    double gas_temperature, double gas_ion_fraction, const double B_com[3],
    const double da_diff_phys[3], double grain_radius_cgs, double dt_phys,
    double gas_mass, int couple_gas,
    double gas_impulse_can[3], double *gas_heating, double *accel_time_min)
{
    for(int k=0;k<3;k++) gas_impulse_can[k]=0;
    *gas_heating=0;
    if(!(dt_phys>0) || !(rho_gas_phys>0) || !(sound_speed_phys>0)) return;
    double total_mass=0, dust_energy_before=0;
    for(int b=0;b<CBE_INTEGRATOR_NBASIS;b++) {
        total_mass += DMAX(moments[b][0],0.0);
        for(int k=0;k<NUMDIMS;k++)
            dust_energy_before += 0.5*cbe_basis_T_r(moments[b],k,k)
                                /(All.cf_atime*All.cf_atime);
    }
    if(!(total_mass>0)) return;
    const double gas_velocity_before[3] = {gas_velocity[0],gas_velocity[1],gas_velocity[2]};
    volatile int coupled = couple_gas && gas_mass>0;
    const int nsweep = coupled ? 2 : 1;
    for(int sweep=0;sweep<nsweep;sweep++) {
        for(int slot=0;slot<CBE_INTEGRATOR_NBASIS;slot++) {
            const int b = (sweep==0) ? slot : CBE_INTEGRATOR_NBASIS-1-slot;
            const double mass = moments[b][0];
            if(!(mass>0)) continue;
            double primitive[CBE_INTEGRATOR_NMOMENTS];
            cbe_moments_to_primitives_row(moments[b],primitive);
            double drift_can[3]={0,0,0}, drift2=0;
            for(int k=0;k<NUMDIMS;k++) {
                drift_can[k]=cbe_basis_p_r(primitive,k)-gas_velocity[k];
                drift2 += drift_can[k]*drift_can[k];
            }
            double trace_stress_can=0;
            for(int k=0;k<NUMDIMS;k++) trace_stress_can += cbe_basis_T_r(primitive,k,k);
            const double v_eff=sqrt(DMAX(0.0,drift2+trace_stress_can))/(All.cf_atime);
            const double rate=grain_stopping_rate(rho_gas_phys,sound_speed_phys,v_eff,
                gas_temperature,gas_ion_fraction,grain_radius_cgs,
                All.Grain_Internal_Density,1,GAMMA_DEFAULT);
            if(!(rate>0)) continue;
            const double inertia=coupled ? 1.0+mass/gas_mass : 1.0;
            const double dt_piece=dt_phys/nsweep;
            const double x0=0.469993*sqrt(GAMMA_DEFAULT)*v_eff/sound_speed_phys;
            const double psi=grain_epstein_supersonic_decay_ratio(x0,inertia*rate,dt_piece);
            const double psi_central=grain_epstein_supersonic_decay_ratio(x0,rate,dt_piece);
            double B_phys[3]={B_com[0]*All.cf_a2inv,B_com[1]*All.cf_a2inv,B_com[2]*All.cf_a2inv};
#if (BOX_SPATIAL_DIMENSION == 2)
#ifdef GRAIN_LORENTZFORCE
            if(fabs(B_phys[0]) > 0 || fabs(B_phys[1]) > 0) endrun(91820);
#endif
#endif
            double Bmag=sqrt(B_phys[0]*B_phys[0]+B_phys[1]*B_phys[1]+B_phys[2]*B_phys[2]);
            double axis[3]={0,0,1}, omega=0;
#ifdef GRAIN_LORENTZFORCE
            if(Bmag>0) {
                for(int k=0;k<3;k++) axis[k]=B_phys[k]/Bmag;
                omega=grain_dynamics_charge_to_mass(grain_radius_cgs,sound_speed_phys,GAMMA_DEFAULT)*Bmag;
            }
#endif
            double rotation[3][3],rotation_central[3][3];
            cbe_dust_rodrigues(axis,-inertia*omega*dt_piece,rotation);
            cbe_dust_rodrigues(axis,-omega*dt_piece,rotation_central);
            double terminal_can[3]={0,0,0}, displaced[3], rotated[3], new_drift[3];
            for(int k=0;k<NUMDIMS;k++) terminal_can[k]=-All.cf_atime*da_diff_phys[k]/rate;
            for(int k=0;k<3;k++) displaced[k]=drift_can[k]-terminal_can[k];
            cbe_dust_matvec(rotation,displaced,rotated);
            for(int k=0;k<3;k++) new_drift[k]=terminal_can[k]+psi*rotated[k];
            double old_p[3], new_p[3]; cbe_basis_p_load_3(moments[b],old_p);
            for(int k=0;k<NUMDIMS;k++) {
                const double old_mean=old_p[k]/mass;
                const double new_mean=coupled
                    ? old_mean+(new_drift[k]-drift_can[k])/inertia
                    : gas_velocity[k]+new_drift[k];
                cbe_basis_p_w(primitive,k,new_mean);
                new_p[k]=mass*new_mean;
            }
            for(int k=NUMDIMS;k<3;k++) new_p[k]=0;
            double stress_old[3][3], tmp[3][3]={{0}}, stress_new[3][3]={{0}};
            cbe_basis_T_load_active(primitive,stress_old);
            for(int i=0;i<NUMDIMS;i++) for(int j=0;j<NUMDIMS;j++)
                for(int q=0;q<NUMDIMS;q++) tmp[i][j]+=rotation_central[i][q]*stress_old[q][j];
            for(int i=0;i<NUMDIMS;i++) for(int j=0;j<NUMDIMS;j++)
                for(int q=0;q<NUMDIMS;q++) stress_new[i][j]+=psi_central*psi_central*tmp[i][q]*rotation_central[j][q];
            cbe_basis_T_store_active(primitive,stress_new);
#ifdef CBE_INTEGRATOR_HEATFLUX
            double q_old[3],q_rot[3]; cbe_basis_q_load_3(primitive,q_old);
            cbe_dust_matvec(rotation_central,q_old,q_rot);
            for(int k=0;k<NUMDIMS;k++) cbe_basis_q_w(primitive,k,psi_central*psi_central*psi_central*q_rot[k]);
#endif
            cbe_primitives_to_moments_row(primitive,moments[b]);
            if(coupled) {
                for(int k=0;k<NUMDIMS;k++) gas_velocity[k]-=(new_p[k]-old_p[k])/gas_mass;
            }
            if(accel_time_min) {
                const double tdrag=1.0/rate;
                if(tdrag<*accel_time_min) *accel_time_min=tdrag;
                if(fabs(omega)>0 && 1.0/fabs(omega)<*accel_time_min) *accel_time_min=1.0/fabs(omega);
            }
        }
    }
    double dust_energy_after=0;
    for(int b=0;b<CBE_INTEGRATOR_NBASIS;b++) for(int k=0;k<NUMDIMS;k++)
        dust_energy_after += 0.5*cbe_basis_T_r(moments[b],k,k)
                           /(All.cf_atime*All.cf_atime);
    for(int k=0;k<NUMDIMS;k++) gas_impulse_can[k]=gas_mass*(gas_velocity[k]-gas_velocity_before[k]);
    double work=0;
    for(int k=0;k<NUMDIMS;k++)
        work += 0.5*(gas_velocity_before[k]+gas_velocity[k])/All.cf_atime
              * gas_impulse_can[k]/All.cf_atime;
    *gas_heating=-(dust_energy_after-dust_energy_before)-work;
}
#endif

/* Active-dim symmetric PSD test via principal minors of the upper-left
 * NUMDIMS x NUMDIMS block. Reduces to scalar nonnegativity in 1D, the
 * 2x2 Sylvester chain in 2D, and the full 3x3 chain in 3D. eps_tol is
 * relative to trace_pos (active diagonals only) at each minor order. */
KOKKOS_INLINE_FUNCTION
bool cbe_symNxN_active_principal_minors_nonneg(const double M[3][3], double eps_tol)
{
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
    double trace_pos = MIN_REAL_NUMBER;
    for(int a=0; a<NUMDIMS; a++) { trace_pos += M[a][a]; }
    if(trace_pos < MIN_REAL_NUMBER) trace_pos = MIN_REAL_NUMBER;
    const double eps_diag = eps_tol * trace_pos;
    for(int a=0; a<NUMDIMS; a++) { if(M[a][a] < -eps_diag) return false; }
#if (NUMDIMS >= 2)
    const double eps_2x2 = eps_tol * trace_pos * trace_pos;
    for(int a=0; a<NUMDIMS; a++)
        for(int b=a+1; b<NUMDIMS; b++)
            if(M[a][a]*M[b][b] - M[a][b]*M[a][b] < -eps_2x2) return false;
#endif
#if (NUMDIMS >= 3)
    const double eps_det = eps_tol * trace_pos * trace_pos * trace_pos;
    const double det = M[0][0] * (M[1][1]*M[2][2] - M[1][2]*M[1][2])
                     - M[0][1] * (M[0][1]*M[2][2] - M[1][2]*M[0][2])
                     + M[0][2] * (M[0][1]*M[1][2] - M[1][1]*M[0][2]);
    if(det < -eps_det) return false;
#endif
    return true;
#else
    (void)M; (void)eps_tol;
    return true;
#endif
}

/* Active-dim symmetric PSD projection in-place on a 3x3 workspace. Outside
 * the active block, entries are assumed zero and are NOT touched (no eigen-
 * value floor on inactive dims -- the trace correction dT_out only counts
 * active diagonals). Algorithm: Jacobi sweep over active (a<b<NUMDIMS) off-
 * diagonals (no-op in 1D), clamp active diagonals to >= eigenvalue_floor,
 * reconstruct via V D V^T on the active block.
 *
 * 3D path: existing 6-sweep over (0,1)/(0,2)/(1,2), matches the pre-commit
 * cbe_project_central_S_to_PSD behavior. 2D: 6 sweeps over (0,1) only --
 * conservative-overkill on a 2x2 (one sweep would suffice; 6 are cheap).
 * 1D: no off-diagonal sweep; floor on S[0][0].
 *
 * Caller provides the eigenvalue_floor (e.g. CBE_SPD_RELATIVE_FLOOR * trace
 * for the face-clamp policy, or 0 for cell-state repair true-PSD). dT_out
 * (nullable) receives the post-minus-pre active-trace change. Non-finite
 * input triggers the same MIN_REAL_NUMBER fallback on active diagonals as
 * the 3D path used. */
KOKKOS_INLINE_FUNCTION
bool cbe_project_central_S_active_to_PSD(double S[3][3], double eigenvalue_floor,
                                         double *dT_out)
{
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
    /* Self-protecting contract: explicitly zero inactive rows/cols on entry
     * so callers that hand in stack workspaces with stale junk cannot
     * pollute the active PSD test or the post-reconstruction store. */
    for(int a=0; a<3; a++) for(int b=0; b<3; b++)
        if(a >= NUMDIMS || b >= NUMDIMS) S[a][b] = 0.0;

    /* Pre-trace over active diagonals. */
    double trace_before = 0.0;
    bool all_finite = true;
    for(int a=0; a<NUMDIMS; a++) {
        if(!isfinite(S[a][a])) { all_finite = false; }
        else trace_before += S[a][a];
        for(int b=a+1; b<NUMDIMS; b++)
            if(!isfinite(S[a][b])) { all_finite = false; }
    }
    if(!all_finite || !isfinite(trace_before)) {
        /* Reset active block to the same MIN_REAL_NUMBER isotropic-floor
         * pattern as the old 3D helper. dT_out reports the post-reset
         * trace; we do NOT compute a delta against a non-finite pre-trace
         * (NaN/Inf would silently poison repair_dT_sum diagnostics). */
        double tr_after = 0.0;
        for(int a=0; a<NUMDIMS; a++) {
            S[a][a] = MIN_REAL_NUMBER;
            tr_after += MIN_REAL_NUMBER;
            for(int b=a+1; b<NUMDIMS; b++) { S[a][b] = 0.0; S[b][a] = 0.0; }
        }
        if(dT_out) *dT_out = tr_after;
        return true;
    }

    /* Working copies for Jacobi: A starts as S on the active block (others 0),
     * V starts as identity on the active block (others 0 -- inactive rows/cols
     * are not rotated). */
    double A[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    double V[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    for(int a=0; a<NUMDIMS; a++) {
        for(int b=0; b<NUMDIMS; b++) A[a][b] = S[a][b];
        V[a][a] = 1.0;
    }

#if (NUMDIMS >= 2)
    /* 6 fixed Jacobi sweeps over active off-diagonals (a<b<NUMDIMS). */
    for(int sweep=0; sweep<6; sweep++) {
        for(int p=0; p<NUMDIMS; p++) for(int q=p+1; q<NUMDIMS; q++) {
            double Apq = A[p][q];
            if(fabs(Apq) < 1.0e-300) continue;
            double theta = (A[q][q] - A[p][p]) / (2.0 * Apq);
            double t;
            if(fabs(theta) > 1.0e15) {
                t = 0.5 / theta;
            } else {
                double sgn = (theta >= 0) ? 1.0 : -1.0;
                t = sgn / (fabs(theta) + sqrt(theta*theta + 1.0));
            }
            const double c   = 1.0 / sqrt(1.0 + t*t);
            const double s   = t * c;
            const double tau = s / (1.0 + c);
            const double App = A[p][p], Aqq = A[q][q];
            A[p][p] = App - t * Apq;
            A[q][q] = Aqq + t * Apq;
            A[p][q] = 0.0; A[q][p] = 0.0;
            for(int r=0; r<NUMDIMS; r++) {
                if(r == p || r == q) continue;
                const double Arp = A[r][p], Arq = A[r][q];
                A[r][p] = Arp - s * (Arq + tau * Arp);
                A[r][q] = Arq + s * (Arp - tau * Arq);
                A[p][r] = A[r][p]; A[q][r] = A[r][q];
            }
            for(int r=0; r<NUMDIMS; r++) {
                const double Vrp = V[r][p], Vrq = V[r][q];
                V[r][p] = Vrp - s * (Vrq + tau * Vrp);
                V[r][q] = Vrq + s * (Vrp - tau * Vrq);
            }
        }
    }
#endif

    /* Diagonals of A post-sweep are the eigenvalues. Check whether any active
     * eigenvalue lies strictly below eigenvalue_floor: if not, S was already
     * PSD relative to the requested floor and we MUST leave it untouched
     * (do not let V*diag*V^T reconstruction roundoff drift S silently while
     * we report dT=0 / floored=false). Matches the pre-refactor 3D helper
     * semantics. */
    bool floored = false;
    double lambda[3] = {0,0,0};
    for(int a=0; a<NUMDIMS; a++) {
        if(A[a][a] < eigenvalue_floor) { floored = true; lambda[a] = eigenvalue_floor; }
        else                            { lambda[a] = A[a][a]; }
    }
    if(!floored) {
        if(dT_out) *dT_out = 0.0;
        return false;
    }

    /* Reconstruct S_active = V * diag(lambda) * V^T on the active block;
     * inactive entries stay at zero. */
    double trace_after = 0.0;
    for(int a=0; a<NUMDIMS; a++) {
        for(int b=a; b<NUMDIMS; b++) {
            double sum = 0.0;
            for(int k=0; k<NUMDIMS; k++) sum += V[a][k] * lambda[k] * V[b][k];
            S[a][b] = sum;
            if(b > a) S[b][a] = sum;
        }
        trace_after += S[a][a];
    }
    /* Floor cannot mathematically reduce trace; protect repair_dT_sum
     * diagnostics against tiny negative reconstruction roundoff (matches
     * the pre-refactor 3D helper's invariant accounting). */
    if(dT_out) {
        double dT = trace_after - trace_before;
        if(!isfinite(dT) || dT < 0.0) dT = 0.0;
        *dT_out = dT;
    }
    return true;
#else
    (void)S; (void)eigenvalue_floor;
    if(dT_out) *dT_out = 0.0;
    return false;
#endif
}
#endif


#ifdef CBE_INTEGRATOR

/* --------------------------------------------------------------------------
 * Basis-pair cost and outgoing-side assignment helpers.
 *
 * Conservation principle: the transfer step in cbe_integrator_flux_functions.h
 * applies -F to source basis and +F to target basis for every transfer.
 * Global mass/p/T conservation holds regardless of which pairing rule is
 * used; different rules produce different mixing patterns.
 *
 * Provides velocity-only cost + greedy outgoing assignment, and a trace-W2
 * cost plus adaptive-free-slot row transform, dispatched by compile-time
 * selectors. One-sided-nearest (= greedy) is the production assignment;
 * a Hungarian assignment is a possible comparator option, not implemented.
 *
 * See also the 'theta uses dp not Face_Area_Vec' note in
 * cbe_integrator_flux_functions.h.
 * -------------------------------------------------------------------------- */

/* Velocity-only squared cost between two basis components:
 *     C = sum over k of (v_a_k - v_b_k)^2
 * Basis-mass denominators floored at MIN_REAL_NUMBER to avoid NaN. */
KOKKOS_INLINE_FUNCTION
double cbe_cost_v_only(const double moments_a[CBE_INTEGRATOR_NMOMENTS],
                       const double moments_b[CBE_INTEGRATOR_NMOMENTS])
{
    double inv_a = 1.0 / DMAX(moments_a[0], MIN_REAL_NUMBER);
    double inv_b = 1.0 / DMAX(moments_b[0], MIN_REAL_NUMBER);
    double c = 0;
    /* 3-vector velocity diff; missing components (k>=NUMDIMS) are 0 via
     * cbe_basis_p_r — same dimension-agnostic algebra as hydro. */
    for(int k=0; k<3; k++) {
        double dv = cbe_basis_p_r(moments_a, k) * inv_a - cbe_basis_p_r(moments_b, k) * inv_b;
        c += dv * dv;
    }
    return c;
}


/* Outgoing-side greedy assignment: given an NBASIS x NBASIS cost matrix C,
 * fill beta_of_alpha[m] = argmin_n C[m][n] for each row m. Multiple alphas
 * may collide on the same beta (asymmetric).
 *
 * Call once with C for a-side outgoing, once with C^T for b-side outgoing. */
KOKKOS_INLINE_FUNCTION
void cbe_assign_outgoing_greedy(
    const double C[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NBASIS],
    int beta_of_alpha[CBE_INTEGRATOR_NBASIS])
{
    for(int m=0; m<CBE_INTEGRATOR_NBASIS; m++) {
        double best = MAX_REAL_NUMBER; int best_n = 0;
        for(int n=0; n<CBE_INTEGRATOR_NBASIS; n++) {
            if(C[m][n] < best) { best = C[m][n]; best_n = n; }
        }
        beta_of_alpha[m] = best_n;
    }
}


/* Trace-W^2 squared cost between two basis components. Rotationally
 * invariant 3D generalization of the 1D reference form
 * C = (v_a - v_b)^2 + (sqrt(S_a) - sqrt(S_b))^2.
 *
 * Velocity term: sum_k (v_a_k - v_b_k)^2, same float-op ordering as
 * cbe_cost_v_only. NMOMENTS=4 builds (no stress slots) reduce to the
 * exact velocity-only sum and are byte-identical to cbe_cost_v_only.
 *
 * Stress term [#if NMOMENTS >= 7]: trace-of-covariance form
 * tr(S) = sum_k (T_kk/m - v_k^2), with each diagonal piece floored at 0
 * before summation to absorb pre-SPD-repair numerical noise. The cost
 * contribution is (sqrt(tr(S_a)) - sqrt(tr(S_b)))^2 -- one scalar add,
 * one sqrt per side, no matrix sqrt. Rotationally invariant; collapses
 * to the 1D reference form exactly when only one stress component is
 * meaningful. A diagonal-only sum would be coordinate-frame dependent and
 * is deliberately not used.
 *
 * Full multivariate Gaussian Wasserstein-2 (needs matrix sqrt of
 * Sigma_a^{1/2} Sigma_b Sigma_a^{1/2}) is NOT this function; if a
 * comparator is ever wanted, it lands as a separate cbe_cost_w2_full
 * symbol and selector.
 *
 * The SSOT pair-matching builder routes to this via the CBE_PAIRING_COST
 * compile-time selector. */
KOKKOS_INLINE_FUNCTION
double cbe_cost_trace_w2(const double moments_a[CBE_INTEGRATOR_NMOMENTS],
                         const double moments_b[CBE_INTEGRATOR_NMOMENTS])
{
    double inv_a = 1.0 / DMAX(moments_a[0], MIN_REAL_NUMBER);
    double inv_b = 1.0 / DMAX(moments_b[0], MIN_REAL_NUMBER);
    double v_a[3], v_b[3];
    double c = 0;
    /* 3-vector velocity diff; missing components zero-padded. */
    for(int k=0; k<3; k++) {
        v_a[k] = cbe_basis_p_r(moments_a, k) * inv_a;
        v_b[k] = cbe_basis_p_r(moments_b, k) * inv_b;
        double dv = v_a[k] - v_b[k];
        c += dv * dv;
    }
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
    /* Active-block trace of central S = sum_{a<NUMDIMS} (T_aa/m - v_a^2),
     * each piece floored at 0 before sqrt. */
    double tr_S_a = 0, tr_S_b = 0;
    for(int a=0; a<NUMDIMS; a++) {
        double S_a_aa = cbe_basis_T_r(moments_a, a, a) * inv_a - v_a[a]*v_a[a];
        double S_b_aa = cbe_basis_T_r(moments_b, a, a) * inv_b - v_b[a]*v_b[a];
        tr_S_a += DMAX(S_a_aa, 0.0);
        tr_S_b += DMAX(S_b_aa, 0.0);
    }
    double dsqrt_S = sqrt(tr_S_a) - sqrt(tr_S_b);
    c += dsqrt_S * dsqrt_S;
#endif
    return c;
}


/* Calibrated weight for the density-continuity term in the pairing cost
 * (C = C_v + CBE_CRHO_LAMBDA * C_rho). PRODUCTION DEFAULT = 0.25. */
static const double CBE_CRHO_LAMBDA = 0.25;

/* v-slope-limiter finite opposite-sign tolerance: ignore a reconstructed sign
 * flip when |predicted| < CBE_VOPPSIGN * scale_v. PRODUCTION DEFAULT = 0.1. */
static const double CBE_VOPPSIGN = 0.1;

/* Pairing cost with phase-space-sheet (density) continuity, used when
 * stale-gradient reconstructed face densities are available:
 *   C_c   = normalized face-centric velocity distance
 *           |du|^2 / (|ua|^2 + |ub|^2 + 2|ua.ub| + trS_a + trS_b)
 *   C_rho = |rho_fa - rho_fb| / (|rho_fa| + |rho_fb| + 1e-3*rho_cell)
 *   C     = C_c + CBE_CRHO_LAMBDA * C_rho
 * rho_fa/rho_fb are the stale-gradient reconstructed face densities of the two
 * bases; vface is the full face-velocity vector (= v_F_normal * A_hat), subtracted
 * per-component so the face-centric velocities are frame-consistent for an
 * arbitrarily-oriented face normal in 3D (reduces to the 1D k=0 subtraction). */
KOKKOS_INLINE_FUNCTION
double cbe_cost_cc_crho(const double Qa[CBE_INTEGRATOR_NMOMENTS],
                        const double Qb[CBE_INTEGRATOR_NMOMENTS],
                        double rho_fa, double rho_fb, const double vface[3], double rho_cell)
{
    /* Both denominators below are regularized by MIN_REAL_NUMBER, which is a
     * pure divide-by-zero guard and carries no physical scale. A fixed additive
     * constant cannot serve here: the two denominators have DIFFERENT dimensions
     * (velocity^2 for C_c, density for C_rho), so one number cannot be small
     * against both, and whichever scale it is tuned to, rescaling the unit
     * changes the cost. Neither denominator needs a physical floor -- each
     * numerator vanishes with its own denominator (du2 <= (|ua|+|ub|)^2;
     * |rho_fa-rho_fb| <= |rho_fa|+|rho_fb|), so the guarded expression is 0/0
     * only in the exactly-degenerate case and evaluates to 0 there. C_rho keeps
     * its genuine relative regularizer 1e-3*rho_cell. */
    double inv_a = 1.0 / DMAX(Qa[0], MIN_REAL_NUMBER);
    double inv_b = 1.0 / DMAX(Qb[0], MIN_REAL_NUMBER);
    double du2 = 0, na = 0, nb = 0, dot = 0, trSa = 0, trSb = 0;
    for(int k=0; k<NUMDIMS; k++) {
        double va = cbe_basis_p_r(Qa, k) * inv_a;
        double vb = cbe_basis_p_r(Qb, k) * inv_b;
        double ua = va - vface[k];   /* face-centric: v relative to face motion along A_hat */
        double ub = vb - vface[k];
        du2 += (ua-ub)*(ua-ub); na += ua*ua; nb += ub*ub; dot += ua*ub;
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
        double Sa = cbe_basis_T_r(Qa, k, k) * inv_a - va*va;
        double Sb = cbe_basis_T_r(Qb, k, k) * inv_b - vb*vb;
        trSa += DMAX(Sa, 0.0); trSb += DMAX(Sb, 0.0);
#endif
    }
    double Cc   = du2 / (na + nb + 2.0*fabs(dot) + trSa + trSb + MIN_REAL_NUMBER);
    double Crho = fabs(rho_fa - rho_fb) / (fabs(rho_fa) + fabs(rho_fb) + 1.0e-3*rho_cell + MIN_REAL_NUMBER);
    return Cc + CBE_CRHO_LAMBDA * Crho;
}


/* Calibrated constants for the two-cost free-slot gate (cbe_apply_fs_gate).
 * Method constants (not runtime or compile-time configuration options). */
static const double CBE_FSGATE_TAU    = 0.04;    /* free-slot-open threshold on the continuation cost */
static const double CBE_FSGATE_DELTA  = 0.02;    /* smoothstep half-width */
static const double CBE_FSGATE_FFF    = 1.0e-2;  /* reliability mass scale f_FS (q_b = m_b/(m_b+f_FS*m_cell)) */
/* Continuation-velocity floor, as a DIMENSIONLESS fraction of a locally-derived
 * velocity scale: v_floor = CBE_FSGATE_VFLOOR_FRAC * V_local, where V_local is the
 * mass-weighted rms spread of the basis mean velocities about the pooled bulk
 * velocity of the two cells (see cbe_apply_fs_gate). Keying the floor to the
 * stream separation the pair of cells actually carries, rather than to a fixed
 * velocity in code units, makes the gate invariant under a rescaling of the
 * problem's velocity unit -- as every other constant in the pairing cost already
 * is. Same construction as the BJ limiter's scale-aware tolerance
 * (CBE_VOPPSIGN * scale_v_k). */
static const double CBE_FSGATE_VFLOOR_FRAC = 0.02;

/* Two-cost free-slot gate on an NBASIS x NBASIS cost matrix. Replaces the old
 * always-on psi reweight: the free-slot fallback fires ONLY when a source has
 * no reliable existing CONTINUATION. Density-amplitude continuity (C_rho, the
 * C2 route cost) must NOT decide that — it is reconstruction/limiter-sensitive
 * (a same-stream like-match across a steep density edge has a small velocity
 * gap but large C_rho). So the trigger is velocity-based and independent of the
 * route cost:
 *   trigger (continuation): C_cont(a,b) = |dv|^2 / (|dv|^2 + S_src + v_floor^2)
 *     velocity-center gap normalized by SOURCE dispersion S_src (a broad target
 *     cannot absorb a cold source's gap; same-center heating stays closed).
 *     v_floor = CBE_FSGATE_VFLOOR_FRAC * V_local regularizes the cold-source
 *     limit S_src -> 0, where the dispersion alone sets no scale. V_local^2 is
 *     the mass-weighted variance of the basis mean velocities about the pooled
 *     bulk velocity, taken over BOTH cells: dv is an inter-cell quantity, so a
 *     cell that is internally single-stream must still be scaled against the
 *     velocity gap to its neighbour. Both Q_src and Q_tgt reach here in the same
 *     absolute frame (cbe_build_flux_frame_Q_from_stored_moments bakes each
 *     cell's Vel in at every call site), so the pooled moment is well-defined.
 *     Empty rows carry zero mass and so do not set the scale. In the fully
 *     degenerate case -- every populated row in both cells at one velocity --
 *     V_local and every dv vanish together, and C_cont -> 0 closes the gate,
 *     which is the correct answer: a perfect continuation exists.
 *   reliability:  q_b = m_b / (m_b + f_FS * m_cell_tgt)   (no hard empty cutoff)
 *   C_fit(a) = min_b [ C_cont(a,b) + eta*(1-q_b) ];  eta = tau
 *   w_FS(a)  = smoothstep( (C_fit - (tau-Delta)) / (2 Delta) )  in [0,1]
 *   C_eff(a,b) = C_route(a,b) * ( 1 - w_FS(a)*(1 - psi_ab) ),  psi=m_b/(m_a+m_b)
 * C (= C_route) is the caller's cost matrix (C_c + lambda*C_rho); routing keeps
 * C_rho. Reliability/routing masses are the cell-centered row masses Q[m][0]
 * (src_masses/target_masses), NOT reconstructed face densities. Direction is
 * asymmetric: caller passes (Q_src,Q_tgt,src_masses,target_masses) for the build
 * direction. The old always-on psi reweight is the w_FS==1 limit of this gate.
 *
 * fired_count_inout is NULLABLE; when non-null, increments once per source row
 * that opens the gate (w_FS > 0.5). Bounded by 2*NBASIS per face. */
KOKKOS_INLINE_FUNCTION
void cbe_apply_fs_gate(
    double C[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NBASIS],
    const double Q_src[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS],
    const double Q_tgt[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS],
    const double src_masses[CBE_INTEGRATOR_NBASIS],
    const double target_masses[CBE_INTEGRATOR_NBASIS],
    int *fired_count_inout)
{
    const int N = CBE_INTEGRATOR_NBASIS;
    const double tau = CBE_FSGATE_TAU, Delta = DMAX(CBE_FSGATE_DELTA, 1.0e-6);
    const double eta = CBE_FSGATE_TAU, f_FS = CBE_FSGATE_FFF;
    double m_cell_tgt = 0.0, sum_rho = 0.0;
    for(int j=0; j<N; j++) { m_cell_tgt += target_masses[j]; sum_rho += src_masses[j] + target_masses[j]; }
    const double eps_rho = 1.0e-8 * sum_rho;

    /* Local velocity scale V_local for the continuation floor: mass-weighted rms
     * spread of the basis mean velocities about the pooled bulk velocity, over
     * both cells. Two passes over the 2N rows; row mass is the same cell-centered
     * Q[m][0] the caller passed as src_masses/target_masses. */
    double vfloor2 = 0.0;
    {
        const double M_pool = DMAX(sum_rho, MIN_REAL_NUMBER);
        double Vbar[3] = {0,0,0};
        for(int r=0; r<2*N; r++) {
            const double *Qr = (r < N) ? Q_src[r] : Q_tgt[r-N];
            const double mr  = DMAX((r < N) ? src_masses[r] : target_masses[r-N], 0.0);
            const double inv = 1.0 / DMAX(Qr[0], MIN_REAL_NUMBER);
            for(int k=0; k<NUMDIMS; k++) Vbar[k] += mr * cbe_basis_p_r(Qr, k) * inv;
        }
        for(int k=0; k<NUMDIMS; k++) Vbar[k] /= M_pool;
        double V2_local = 0.0;
        for(int r=0; r<2*N; r++) {
            const double *Qr = (r < N) ? Q_src[r] : Q_tgt[r-N];
            const double mr  = DMAX((r < N) ? src_masses[r] : target_masses[r-N], 0.0);
            const double inv = 1.0 / DMAX(Qr[0], MIN_REAL_NUMBER);
            double d2 = 0.0;
            for(int k=0; k<NUMDIMS; k++) { double d = cbe_basis_p_r(Qr, k)*inv - Vbar[k]; d2 += d*d; }
            V2_local += mr * d2;
        }
        V2_local /= M_pool;
        vfloor2 = CBE_FSGATE_VFLOOR_FRAC * CBE_FSGATE_VFLOOR_FRAC * DMAX(V2_local, 0.0);
    }
    double q[CBE_INTEGRATOR_NBASIS];
    for(int j=0; j<N; j++) q[j] = target_masses[j] / (target_masses[j] + f_FS*m_cell_tgt + MIN_REAL_NUMBER);
    for(int m=0; m<N; m++) {
        if(src_masses[m] <= eps_rho) continue;   /* floor-mass source: skip (orthogonal) */
        /* source basis velocity + dispersion (absolute frame), for C_cont */
        double inv_a = 1.0 / DMAX(Q_src[m][0], MIN_REAL_NUMBER);
        double va[3] = {0,0,0}, S_src = 0.0;
        for(int k=0; k<NUMDIMS; k++) va[k] = cbe_basis_p_r(Q_src[m], k) * inv_a;
        for(int k=0; k<NUMDIMS; k++) { double s = cbe_basis_T_r(Q_src[m], k, k) * inv_a - va[k]*va[k]; S_src += DMAX(s, 0.0); }
        /* C_fit = min over reliable targets of C_cont + eta*(1-q) */
        double Cfit = 1.0e30;
        for(int b=0; b<N; b++) {
            double inv_b = 1.0 / DMAX(Q_tgt[b][0], MIN_REAL_NUMBER), dv2 = 0.0;
            for(int k=0; k<NUMDIMS; k++) { double vb = cbe_basis_p_r(Q_tgt[b], k) * inv_b; dv2 += (va[k]-vb)*(va[k]-vb); }
            /* MIN_REAL_NUMBER guards the fully-degenerate case only: with the
             * floor now scaled by V_local, all three denominator terms can
             * vanish together (one velocity, no dispersion), and dv2 vanishes
             * with them -- so this evaluates C_cont = 0, gate closed. */
            double Ccont = dv2 / (dv2 + S_src + vfloor2 + MIN_REAL_NUMBER);
            double c = Ccont + eta*(1.0 - q[b]);
            if(c < Cfit) Cfit = c;
        }
        double tt = (Cfit - (tau - Delta)) / (2.0*Delta);
        tt = (tt < 0.0) ? 0.0 : ((tt > 1.0) ? 1.0 : tt);
        double wFS = tt*tt*(3.0 - 2.0*tt);
        for(int p=0; p<N; p++) {
            double psi = target_masses[p] / (src_masses[m] + target_masses[p] + eps_rho);
            C[m][p] *= (1.0 - wFS*(1.0 - psi));
        }
        if(fired_count_inout && wFS > 0.5) { (*fired_count_inout)++; }
    }
}


/* SSOT pair-matching builder. Single
 * canonical helper used by the flux body, gradient LSQ accumulator, and
 * BJ limiter to produce basis-pair matchings. Replaces three open-coded
 * (cost-matrix build + greedy assignment) patterns; all three call sites
 * reduce to one call to this helper.
 *
 * Cost: dispatched on the compile-time selector CBE_PAIRING_COST.
 *
 * Free-slot: applied iff the compile-time selector
 * CBE_PAIRING_USE_FREE_SLOT is 1. Direction is
 * asymmetric: the a->b pass uses source = Q_a masses, target = Q_b
 * masses; the b->a pass (only built when alpha_of_beta_for_b is
 * non-null) builds a fresh cost matrix and uses source = Q_b masses,
 * target = Q_a masses. The b->a matrix is NOT the transpose of the a->b
 * matrix when free-slot is on, because free-slot transforms each row
 * with the directional mass ratio.
 *
 * Assignment: cbe_assign_outgoing_greedy (one-sided-nearest per side).
 *
 * Outputs:
 *   beta_of_alpha_for_a[m] = b-side basis matched as a's outgoing target
 *                            for a-side basis m. ALWAYS written.
 *   alpha_of_beta_for_b[n] = a-side basis matched as b's outgoing target
 *                            for b-side basis n. Optional -- pass NULL if
 *                            only one direction is needed (gradient/BJ
 *                            limiter call sites). Flux passes a real
 *                            pointer (both directions needed).
 *   free_slot_fired_count_inout: nullable counter (see
 *                            cbe_apply_fs_gate). Flux call
 *                            site passes &out.cbe_pairing_free_
 *                            slot_count; gradient and BJ-limiter call
 *                            sites pass NULL since pre-pass matching is
 *                            not a flux-pairing decision.
 *   rho_face_a/rho_face_b:   per-basis stale-gradient reconstructed face
 *                            densities (NBASIS each). When both non-NULL, the
 *                            cost includes the density-continuity term
 *                            (cbe_cost_cc_crho); NULL on either side falls back
 *                            to the velocity/trace cost. vface is the full
 *                            face-velocity vector (= v_F_normal * A_hat) used by
 *                            the face-centric velocity cost. */
KOKKOS_INLINE_FUNCTION
void cbe_build_pair_matching(
    const double Q_a[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS],
    const double Q_b[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS],
    int beta_of_alpha_for_a[CBE_INTEGRATOR_NBASIS],
    int alpha_of_beta_for_b[CBE_INTEGRATOR_NBASIS],
    int *free_slot_fired_count_inout,
    const double *rho_face_a, const double *rho_face_b, const double vface[3])
{
    const int N = CBE_INTEGRATOR_NBASIS;
    /* Density-continuity cost is used iff the caller supplied stale-gradient
     * reconstructed face densities for both sides (gradient/flux passes with
     * gradients on). Otherwise fall back to the velocity/trace cost. */
    const bool use_crho = (rho_face_a != (const double*)0 && rho_face_b != (const double*)0);
    double rho_cell_a = 0.0, rho_cell_b = 0.0;
    if(use_crho) { for(int m=0;m<N;m++){ rho_cell_a += Q_a[m][0]; rho_cell_b += Q_b[m][0]; } }

    /* a->b cost matrix. */
    double C_ab[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NBASIS];
    for(int m=0; m<N; m++) {
        for(int n=0; n<N; n++) {
            if(use_crho) { C_ab[m][n] = cbe_cost_cc_crho(Q_a[m], Q_b[n], rho_face_a[m], rho_face_b[n], vface, rho_cell_a); }
#if (CBE_PAIRING_COST == CBE_COST_TRACE_W2)
            else C_ab[m][n] = cbe_cost_trace_w2(Q_a[m], Q_b[n]);
#else
            else C_ab[m][n] = cbe_cost_v_only(Q_a[m], Q_b[n]);
#endif
        }
    }
#if CBE_PAIRING_USE_FREE_SLOT
    {
        double src_masses[CBE_INTEGRATOR_NBASIS];
        double tgt_masses[CBE_INTEGRATOR_NBASIS];
        for(int m=0; m<N; m++) {
            src_masses[m] = Q_a[m][0];
            tgt_masses[m] = Q_b[m][0];
        }
        cbe_apply_fs_gate(C_ab, Q_a, Q_b, src_masses, tgt_masses,
                          free_slot_fired_count_inout);
    }
#else
    (void)free_slot_fired_count_inout;
#endif
    cbe_assign_outgoing_greedy(C_ab, beta_of_alpha_for_a);

    if(alpha_of_beta_for_b) {
        /* b->a cost matrix (separately built; not a transpose of C_ab
         * because free-slot is direction-asymmetric). */
        double C_ba[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NBASIS];
        for(int m=0; m<N; m++) {
            for(int n=0; n<N; n++) {
                if(use_crho) { C_ba[m][n] = cbe_cost_cc_crho(Q_b[m], Q_a[n], rho_face_b[m], rho_face_a[n], vface, rho_cell_b); }
#if (CBE_PAIRING_COST == CBE_COST_TRACE_W2)
                else C_ba[m][n] = cbe_cost_trace_w2(Q_b[m], Q_a[n]);
#else
                else C_ba[m][n] = cbe_cost_v_only(Q_b[m], Q_a[n]);
#endif
            }
        }
#if CBE_PAIRING_USE_FREE_SLOT
        {
            double src_masses[CBE_INTEGRATOR_NBASIS];
            double tgt_masses[CBE_INTEGRATOR_NBASIS];
            for(int m=0; m<N; m++) {
                src_masses[m] = Q_b[m][0];
                tgt_masses[m] = Q_a[m][0];
            }
            cbe_apply_fs_gate(C_ba, Q_b, Q_a, src_masses, tgt_masses,
                              free_slot_fired_count_inout);
        }
#endif
        cbe_assign_outgoing_greedy(C_ba, alpha_of_beta_for_b);
    }
}


/* --------------------------------------------------------------------------
 * SSOT scalar c_x = sqrt(gamma_e * n_hat . S . n_hat), gamma_e = 3.
 * Computed from one basis row of stored raw second moments R = <v(x)v>;
 * central stress is S = R - v(x)v. NMOMENTS=4 (no stress stored) returns 0;
 * NMOMENTS>=7 uses diagonal-only (S_kk = R_kk - v_k^2) since off-diagonal
 * raw moments are absent in 7-moment builds; NMOMENTS>=10 uses the full
 * 3D tensor. Negative n_hat.S.n_hat (should not occur post cbe_clamp_face_Q
 * SPD enforcement; defensive) returns 0.
 *
 * Used by:
 *   - cbe_face_K_and_vn_from_Q -- fills per-basis c_x array for downstream
 *     vacuum-flux residual evaluation and bracket-pad sizing.
 *   - cbe_flux_tophat_vacuum -- gets its scalar c_x from here while still
 *     building the per-basis stress contraction S_n[] locally for the
 *     full-tensor flux.
 * -------------------------------------------------------------------------- */
/* Effective adiabatic index for the CBE signal/sound speed: c = sqrt(gamma_eff * n.S.n).
 * gamma_eff = 3 is the 10-moment (Maxwellian) closure value; SINGLE definition point,
 * shared by the per-basis face signal speed (c_x, below) and the fluid HLLC collisional
 * sound speed (cbe_flux_collisional_hllc). Users may retune here. */
static const double CBE_SIGNAL_GAMMA_EFF = 3.0;

KOKKOS_INLINE_FUNCTION
double cbe_face_normal_stress_speed_from_Qrow(
    const double moments[CBE_INTEGRATOR_NMOMENTS],
    const double n_hat[3])
{
    if(!(moments[0] > MIN_REAL_NUMBER)) return 0;
    const double inv_rho = 1.0 / moments[0];
    /* Always-3-vector velocity. Missing components zero-padded by the helper.
     * Stress block runs only under SECONDMOMENT and loops over the active
     * NUMDIMS x NUMDIMS block via cbe_basis_T_load_active_scaled. The
     * layout is dim-agnostic; the SECONDMOMENT D!=3 fence
     * was lifted and the frame-conversion bookkeeping was
     * moved into the drift-kick absolute round-trip via
     * cbe_relative_row_to_absolute / cbe_absolute_to_relative_row. */
    double v[3]; cbe_basis_v_load_3(moments, v);
    double nSn = 0;
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
    {
        /* R = T / m on the active block; inactive entries stay at zero so the
         * n^T S n contraction below restricts to active dimensions of n_hat. */
        double R[3][3];
        cbe_basis_T_load_active_scaled(moments, inv_rho, R);
        for(int k=0; k<NUMDIMS; k++) {
            double s = 0;
            for(int l=0; l<NUMDIMS; l++) s += (R[k][l] - v[k]*v[l]) * n_hat[l];
            nSn += n_hat[k] * s;
        }
    }
#endif
    return (nSn > 0) ? sqrt(CBE_SIGNAL_GAMMA_EFF * nSn) : 0;
}

#if defined(CBE_INTEGRATOR_HEATFLUX)
/* Regularized Grad closure q_i=(trS delta_ij+2S_ij)lambda_j and its exact
 * worst-direction skew.  Diagonal regularization is used only when a cold
 * eigen-direction makes either solve singular. */
KOKKOS_INLINE_FUNCTION
bool cbe_heatflux_solve_sym(const double A[3][3],const double b[3],double x[3],double floor)
{
    double M[3][3]={{0,0,0},{0,0,0},{0,0,0}};
    for(int i=0;i<NUMDIMS;i++)for(int j=0;j<NUMDIMS;j++)M[i][j]=A[i][j];
    for(int i=0;i<NUMDIMS;i++)M[i][i]+=floor;
    if(NUMDIMS==1){if(!(fabs(M[0][0])>MIN_REAL_NUMBER))return false;x[0]=b[0]/M[0][0];return isfinite(x[0]);}
    if(NUMDIMS==2){const double d=M[0][0]*M[1][1]-M[0][1]*M[1][0];if(!(fabs(d)>MIN_REAL_NUMBER))return false;
        x[0]=(b[0]*M[1][1]-M[0][1]*b[1])/d;x[1]=(M[0][0]*b[1]-b[0]*M[1][0])/d;return isfinite(x[0])&&isfinite(x[1]);}
    const double c00=M[1][1]*M[2][2]-M[1][2]*M[2][1];
    const double c01=M[1][2]*M[2][0]-M[1][0]*M[2][2];
    const double c02=M[1][0]*M[2][1]-M[1][1]*M[2][0];
    const double c10=M[0][2]*M[2][1]-M[0][1]*M[2][2];
    const double c11=M[0][0]*M[2][2]-M[0][2]*M[2][0];
    const double c12=M[0][1]*M[2][0]-M[0][0]*M[2][1];
    const double c20=M[0][1]*M[1][2]-M[0][2]*M[1][1];
    const double c21=M[0][2]*M[1][0]-M[0][0]*M[1][2];
    const double c22=M[0][0]*M[1][1]-M[0][1]*M[1][0];
    const double det=M[0][0]*c00+M[0][1]*c01+M[0][2]*c02;
    if(!(fabs(det)>MIN_REAL_NUMBER))return false;
    x[0]=(c00*b[0]+c10*b[1]+c20*b[2])/det;
    x[1]=(c01*b[0]+c11*b[1]+c21*b[2])/det;
    x[2]=(c02*b[0]+c12*b[1]+c22*b[2])/det;
    return isfinite(x[0])&&isfinite(x[1])&&isfinite(x[2]);
}

KOKKOS_INLINE_FUNCTION
void cbe_heatflux_lambda_and_skew(const double S[3][3],const double qtilde[3],
                                  double lambda_out[3],double *shat_worst)
{
    for(int k=0;k<3;k++)lambda_out[k]=0.0;
    double trS=0.0;for(int k=0;k<NUMDIMS;k++)trS+=S[k][k];
    const double s_scale=trS/(double)NUMDIMS;
    if(!(s_scale>MIN_REAL_NUMBER)){*shat_worst=0.0;return;}
    const double inv_s=1.0/s_scale, fl=1.0e-12;
    double Sn[3][3]={{0,0,0},{0,0,0},{0,0,0}}, An[3][3]={{0,0,0},{0,0,0},{0,0,0}}, qn[3]={0,0,0};
    for(int i=0;i<NUMDIMS;i++) {
        qn[i]=qtilde[i]*inv_s;
        for(int j=0;j<NUMDIMS;j++) { Sn[i][j]=S[i][j]*inv_s; An[i][j]=2.0*Sn[i][j]+((i==j)?(double)NUMDIMS:0.0); }
    }
    bool ok=cbe_heatflux_solve_sym(An,qn,lambda_out,0.0);
    if(!ok)ok=cbe_heatflux_solve_sym(An,qn,lambda_out,fl);
    double Sinv_l[3]={0,0,0};
    if(ok){ok=cbe_heatflux_solve_sym(Sn,lambda_out,Sinv_l,0.0);if(!ok)ok=cbe_heatflux_solve_sym(Sn,lambda_out,Sinv_l,fl);}
    double z=0.0;for(int k=0;k<NUMDIMS;k++)z+=lambda_out[k]*Sinv_l[k]*inv_s;
    *shat_worst=(ok&&z>0.0&&isfinite(z))?3.0*sqrt(z):0.0;
}
#endif


/* --------------------------------------------------------------------------
 * SSOT one-sided vacuum mass-flux density per unit face area, per basis. Branches
 * on the source-side outward normal velocity u_out exactly as the full
 * flux solver (cbe_flux_tophat_vacuum) does for its mass slot; extracting it
 * lets the v_F root-find residual and the deposited flux use bit-identical
 * branching, which is the requirement of the strict-root-found policy
 * (basis-summed F_m at v_F == 0 implies cell-summed mass conservation).
 *
 * F_m branching is scheme-dependent (set below by CBE_INTEGRATOR_RP_GAUSSIAN);
 * for the compact-support top-hat #else scheme:
 *   u_out >=  c_x       -> rho * u_out              (cold F0 supersonic)
 *  -c_x <  u_out <  c_x -> rho * (c_x/4)(1+u_out/c_x)^2   (warm fan)
 *   u_out <= -c_x       -> 0                        (vacuum, no outflow)
 *
 * Cold limit c_x -> 0: F0 branch for u_out > 0, F = 0 for u_out < 0
 * (recovers cold-F0 cleanly when no stress is stored or n.S.n is zero).
 * -------------------------------------------------------------------------- */

/* Per-basis face-flux scalars (SSOT): mass flux density per unit area F_m, and
 * the pressure (pstress) and intrinsic-stress (gomega) flux COEFFICIENTS, all
 * for the SELECTED flux scheme. The single compile switch CBE_INTEGRATOR_RP_GAUSSIAN
 * flips compact-support top-hat <-> exact one-sided Gaussian (kinetic) HERE, in
 * this one place; both
 * consumers -- the v_F-normal root-find residual and the full flux solver
 * cbe_flux_tophat_vacuum -- call this, so they can never disagree on the scheme.
 * Inputs are complete in (rho, u_out, c_x): sigma_x = c_x/sqrt(3), with
 * sigma_x^2 = n.S.n the normal central stress; u_out is the source-side outward
 * normal velocity relative to the (moving) face.
 *
 * The full flux is assembled identically for either scheme (cbe_flux_tophat_vacuum):
 *   F_mass   = F_m
 *   F_mom_k  = v_k F_m + pstress * S_n_k
 *   F_T_kl   = R_kl F_m + pstress (v_k S_n_l + v_l S_n_k) + gomega S_n_k S_n_l
 * Top-hat:  compact-support uniform-in-v approximate solver, warm fan
 *           -c_x < u_out < c_x; pstress and gomega both nonzero (see #else).
 * Gaussian: with xi = u_out/sigma_x, Phi = normal CDF, phi = normal PDF,
 *   F_m = rho (sigma_x phi + u_out Phi);  pstress = rho Phi;  gomega = rho phi / sigma_x.
 * F_m is monotone non-decreasing in u_out for both (top-hat warm-fan slope
 * (rho/2)(1+u') >= 0; Gaussian slope rho*Phi in [0,rho]) -> the residual stays
 * monotone, bisection converges.
 *
 * This is a flux-SCHEME / coefficient model: a new scheme (with different
 * pstress/gomega coefficients) is added as another branch here, and both
 * consumers inherit it for free. */
struct CbeFaceFluxScalars { double F_m; double pstress; double gomega; };

/* shp: ARM-NATIVE face-shape skew dof (top-hat: a; Gaussian: split-normal r),
 * precomputed once per basis per face. a=0/r=1 is the exact symmetric path.
 * Under HEATFLUX the
 * skew corrections to F_m/pstress/gomega are added as ANALYTIC deltas
 * m_j(shp)-m_j(symmetric) so they vanish at zero skew identically. Ignored when
 * HEATFLUX is off (callers pass 0.0). */
KOKKOS_INLINE_FUNCTION
CbeFaceFluxScalars cbe_face_flux_scalars(double rho, double u_out, double c_x, double shp)
{
    CbeFaceFluxScalars s;
#if defined(CBE_INTEGRATOR_RP_GAUSSIAN)
    if(c_x <= MIN_REAL_NUMBER) {                       /* cold / zero-stress: F0 free-stream */
        s.F_m = (u_out > 0.0) ? rho * u_out : 0.0; s.pstress = 0.0; s.gomega = 0.0;
        return s;
    }
    const double sigma_x = c_x / 1.7320508075688772;   /* sqrt(3) */
    const double xi      = u_out / sigma_x;
    const double Phi     = 0.5 * erfc(-xi / 1.4142135623730951);    /* normal CDF, /sqrt(2) */
    const double phi     = exp(-0.5*xi*xi) / 2.5066282746310002;    /* normal PDF, /sqrt(2pi) */
    s.F_m     = rho * (sigma_x * phi + u_out * Phi);
    s.pstress = rho * Phi;
    s.gomega  = rho * phi / sigma_x;
#else
    /* Compact-support "top hat" (uniform-in-v) one-sided kinetic flux: the
     * approximate solver derived from a constant-density velocity DF with the
     * same (rho, <v>, S), exact for the 1D collisionless Riemann problem. The
     * edge of support is c_x = sqrt(3) sigma_x, so the warm fan spans
     * -c_x < u_out < c_x (participation boundary -c_x). With u' = u_out/c_x:
     *   w'     = (c_x/4)(1+u')^2                 -> F_m     = rho w'
     *   zeta'  = ((2-u')/4)(1+u')^2              -> pstress = rho zeta'
     *   omega' = (sqrt(3)/8)(1-u'^2)^2           -> gomega  = rho omega'/sigma_x
     *                                                       = (3/8) rho (1-u'^2)^2 / c_x
     * Matches the exact Gaussian in pressure at u_out=0 (zeta=1/2) and to ~8% in
     * mass flux; the conduction term is ~2x smaller at its peak and truncates
     * exactly to 0 for |u_out| >= c_x, in contrast to the Gaussian's slow tail. */
    if(c_x <= MIN_REAL_NUMBER) {                       /* cold / zero-stress: F0 free-stream */
        s.F_m = (u_out > 0.0) ? rho * u_out : 0.0; s.pstress = 0.0; s.gomega = 0.0;
        return s;
    }
    if(u_out >= c_x)      { s.F_m = rho * u_out; s.pstress = rho; s.gomega = 0.0; }   /* cold F0 */
    else if(u_out > -c_x) {                            /* warm fan */
        const double up   = u_out / c_x;
        const double onep = 1.0 + up;
        const double omu2 = 1.0 - up*up;
        s.F_m     = 0.25  * rho * c_x * onep * onep;
        s.pstress = 0.25  * rho * (2.0 - up) * onep * onep;
        s.gomega  = 0.375 * rho * (omu2 * omu2) / c_x;
    }
    else                  { s.F_m = 0.0; s.pstress = 0.0; s.gomega = 0.0; }           /* vacuum */
#endif
#if defined(CBE_INTEGRATOR_HEATFLUX)
    /* Skew corrections: additive deltas of the one-sided moments, mapped onto
     * the (F_m, pstress, gomega) coefficients by the exact identities
     *   F_m = m1 ; pstress = (m2 - u_out m1)/S ; gomega = (m3 - 2u_out m2
     *   + u_out^2 m1)/S^2 - m1/S ,   S = sigma_x^2 = c_x^2/3.
     * Deltas are relative to the arm's symmetric shape, so they are
     * analytically zero at zero skew and the symmetric result above is
     * left untouched (a zero-skew face reproduces the second-moment scheme). */
    const double symmetric_shp =
#if defined(CBE_INTEGRATOR_RP_GAUSSIAN)
        1.0;
#else
        0.0;
#endif
    if(shp != symmetric_shp && c_x > MIN_REAL_NUMBER) {
        double j_s[5], j_0[5];
        cbe_shape_onesided_central_moments(rho, u_out, c_x, shp, j_s);
        cbe_shape_onesided_central_moments(rho, u_out, c_x, symmetric_shp, j_0);
        const double dj0 = j_s[0] - j_0[0];
        const double dj1 = j_s[1] - j_0[1];
        const double dj2 = j_s[2] - j_0[2];
        const double dj3 = j_s[3] - j_0[3];
        const double dM0 = u_out * dj0 + dj1;
        const double dM1 = u_out * dj1 + dj2;
        const double dM2 = u_out * dj2 + dj3;
        const double invS = 3.0 / (c_x * c_x);        /* 1/sigma_x^2 */
        s.F_m     += dM0;
        s.pstress += dM1 * invS;
        s.gomega  += dM2 * invS * invS - dM0 * invS;
    }
#else
    (void)shp;
#endif
    return s;
}


#if defined(CBE_INTEGRATOR_COLLISIONS)
KOKKOS_INLINE_FUNCTION
void cbe_flux_collisional_ale_state(double rho, double u_normal,
                                    const double velocity[3], double pressure,
                                    const double n_hat[3],
                                    double Gc[CBE_INTEGRATOR_NMOMENTS])
{
    Gc[0] = rho * u_normal;
    for(int k = 0; k < NUMDIMS; k++)
        cbe_basis_p_w(Gc, k, Gc[0] * velocity[k] + pressure * n_hat[k]);
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
    for(int a = 0; a < NUMDIMS; a++) {
        for(int b = a; b < NUMDIMS; b++) {
            const double delta_ab = (a == b) ? 1.0 : 0.0;
            cbe_basis_T_w(Gc, a, b,
                Gc[0] * velocity[a] * velocity[b]
                + pressure * (u_normal * delta_ab
                              + velocity[a] * n_hat[b]
                              + velocity[b] * n_hat[a]));
        }
    }
#endif
#if defined(CBE_INTEGRATOR_HEATFLUX)
    if(rho>MIN_REAL_NUMBER){const double theta=pressure/rho;double u2=0.0,un=0.0;for(int k=0;k<NUMDIMS;k++){u2+=velocity[k]*velocity[k];un+=velocity[k]*n_hat[k];}
        const double H=u2+((double)NUMDIMS+2.0)*theta;
        for(int k=0;k<NUMDIMS;k++){const double Q=rho*velocity[k]*H;cbe_basis_q_w(Gc,k,u_normal*Q+pressure*(H*n_hat[k]+2.0*velocity[k]*un));}}
#endif
}

/* --------------------------------------------------------------------------
 * Fluid HLLC collisional flux for the collisional Riemann term (method paper,
 * "How Collisional Can the Method Go?"). This is the strongly-collisional
 * counterpart of the collisionless one-sided vacuum flux: in the collisional
 * limit the operator-split vacuum RP breaks down (mean free path << face size),
 * and the per-face flux should instead approach the fluid HLLC solution. The
 * two are blended by the mean-free-path weight w_c = exp(-Delta_x rho sigma/mu)
 * at the call site (cbe_integrator_flux_compute_pair): the effective flux is
 *   G_eff_alpha = w_c G_vacuum_alpha + (1-w_c)(m_alpha/m_cell) G_HLLC_collisional
 * so w_c -> 1 (collisionless) recovers the pure vacuum flux exactly, and w_c ->
 * 0 (fluid limit) recovers an MFM-like state: mass flux -> 0 (F_HLLC has zero
 * mass flux, consistent with the CBE volume/face partition), with pressure and
 * PdV work exchanged across the face.
 *
 * All inputs are CELL-bulk (summed over bases), face-normal, face-relative:
 *   rho_K   physical cell density (m_cell/V_cell)
 *   vn_K    (<v_K> . n_hat) - v_F_n     face-relative normal cell velocity
 *   P_K     rho_K Tr(S^com_K)/D         isotropic cell pressure
 *   c_K     sqrt(CBE_SIGNAL_GAMMA_EFF * n.S^com_K.n)   signal speed (same convention as c_x)
 * vn_K are FACE-RELATIVE (vn = <v>.n_hat - v_F_normal); v_F_normal is the face
 * velocity, needed to put the pressure-work energy flux back into the lab frame.
 * Output Gc[] is the PER-UNIT-AREA flux (mass, momentum, 2nd-moment slots) in the
 * n_hat-outward frame; the caller multiplies by |Area| and distributes by mass
 * fraction. Contact-following faces return the zero-mass pressure/work flux.
 * Prescribed faces sample the upwind or star state at the face velocity and
 * include ALE advection of mass, momentum, and second moments.
 * -------------------------------------------------------------------------- */
KOKKOS_INLINE_FUNCTION
void cbe_flux_collisional_hllc(double rho_L, double vn_L, const double v_L[3], double P_L, double c_L,
                               double rho_R, double vn_R, const double v_R[3], double P_R, double c_R,
                               double v_F_normal, const double n_hat[3],
                               CbeFaceMotionPolicy motion_policy,
                               double Gc[CBE_INTEGRATOR_NMOMENTS])
{
    for(int k = 0; k < CBE_INTEGRATOR_NMOMENTS; k++) Gc[k] = 0.0;
    const double c_star = DMAX(c_L, c_R);
    const double S_L = DMIN(vn_L, vn_R) - c_star;
    const double S_R = DMAX(vn_L, vn_R) + c_star;
    if(motion_policy == CBE_FACE_VEL_PRESCRIBED) {
        if(S_L >= 0.0) {
            cbe_flux_collisional_ale_state(rho_L, vn_L, v_L, P_L, n_hat, Gc);
            return;
        }
        if(S_R <= 0.0) {
            cbe_flux_collisional_ale_state(rho_R, vn_R, v_R, P_R, n_hat, Gc);
            return;
        }
    }
    const double eta_L = rho_L * (S_L - vn_L);
    const double eta_R = rho_R * (S_R - vn_R);
    const double deta  = eta_L - eta_R;
    if(!(fabs(deta) > MIN_REAL_NUMBER)) return;
    const double inv_deta = 1.0 / deta;
    const double S_star = ((P_R - P_L) + (eta_L * vn_L - eta_R * vn_R)) * inv_deta;
    const double P_star = (P_L * eta_R - P_R * eta_L + eta_L * eta_R * (vn_R - vn_L)) * (-inv_deta);
    if(!(P_star > 0.0)) return;
#if defined(CBE_INTEGRATOR_HEATFLUX)
    double rho_star=0.0,u_star[3]={0,0,0};
    if(fabs(S_star)<=1.0e-12*DMAX(c_star,MIN_REAL_NUMBER)) {
        const double rsum=rho_L+rho_R;
        if(rsum>MIN_REAL_NUMBER) rho_star=2.0*rho_L*rho_R/rsum;
        for(int k=0;k<NUMDIMS;k++) u_star[k]=0.5*(v_L[k]+v_R[k])+(S_star-0.5*(vn_L+vn_R))*n_hat[k];
    } else {
        const bool star_left=(S_star>0.0);const double *v_side_star=star_left?v_L:v_R;
        const double rho_side_star=star_left?rho_L:rho_R,S_side_star=star_left?S_L:S_R,vn_side_star=star_left?vn_L:vn_R;
        const double denom_star=S_side_star-S_star;
        for(int k=0;k<3;k++) u_star[k]=v_side_star[k];
        if(fabs(denom_star)>MIN_REAL_NUMBER){rho_star=rho_side_star*(S_side_star-vn_side_star)/denom_star;for(int k=0;k<NUMDIMS;k++)u_star[k]+=(S_star-vn_side_star)*n_hat[k];}
    }
#endif
    if(motion_policy == CBE_FACE_VEL_PRESCRIBED) {
#if defined(CBE_INTEGRATOR_HEATFLUX)
        if(fabs(S_star)<=1.0e-12*DMAX(c_star,MIN_REAL_NUMBER)) {
            if(rho_star>MIN_REAL_NUMBER&&isfinite(rho_star))
                cbe_flux_collisional_ale_state(rho_star, S_star, u_star, P_star, n_hat, Gc);
            return;
        }
#endif
        const bool sample_left = (S_star >= 0.0);
        const double *v_side = sample_left ? v_L : v_R;
        const double rho_side = sample_left ? rho_L : rho_R;
        const double S_side = sample_left ? S_L : S_R;
        const double vn_side = sample_left ? vn_L : vn_R;
        const double denom = S_side - S_star;
        if(!(fabs(denom) > MIN_REAL_NUMBER)) return;
        const double rho_sample = rho_side * (S_side - vn_side) / denom;
        double v_sample[3] = {v_side[0], v_side[1], v_side[2]};
        for(int k = 0; k < NUMDIMS; k++)
            v_sample[k] += (S_star - vn_side) * n_hat[k];
        if(!(rho_sample > 0.0) || !isfinite(rho_sample)) return;
        cbe_flux_collisional_ale_state(rho_sample, S_star, v_sample,
                                        P_star, n_hat, Gc);
        return;
    }
    /* F1: zero mass flux; momentum = P_star n_hat; 2nd-moment (energy) is the
     * lab-frame pressure work P_star * (S_star + v_F_normal) * 2/D on the diagonal
     * (isotropic; off-diagonals zero). S_star is the face-relative contact speed;
     * adding v_F_normal converts to the lab frame the moments are stored in. */
#if defined(CBE_INTEGRATOR_HEATFLUX)
    if(rho_star>MIN_REAL_NUMBER&&isfinite(rho_star)) {
        cbe_flux_collisional_ale_state(rho_star, 0.0, u_star, P_star, n_hat, Gc);
        return;
    }
#endif
    for(int k = 0; k < NUMDIMS; k++) cbe_basis_p_w(Gc, k, P_star * n_hat[k]);
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
    const double e_diag = 2.0 * P_star * (S_star + v_F_normal) / (double)NUMDIMS;
    for(int a = 0; a < NUMDIMS; a++) cbe_basis_T_w(Gc, a, a, e_diag);
#endif
}
#endif /* CBE_INTEGRATOR_COLLISIONS */


/* --------------------------------------------------------------------------
 * Per-face root-found face-normal velocity v_F_n. Returns net
 * per-unit-area face mass flux at trial v_F_n, summing the one-sided vacuum
 * mass-flux contribution (scheme per cbe_face_flux_scalars) from every basis
 * on both sides.
 *
 * Sign convention matches the deposited flux: i-side
 * basis outflow (u_out_i = v_alpha_n_i - v_F_n) carries mass in +A_hat,
 * j-side basis outflow (u_out_j = v_F_n - v_alpha_n_j) carries mass in
 * -A_hat. Net flux in +A_hat is therefore
 *
 *   r(v_F_n) = sum_m  F_m(K_i[m], u_out_i, c_x_i[m])
 *            - sum_m  F_m(K_j[m], u_out_j, c_x_j[m]).
 *
 * Monotone non-increasing in v_F_n (each per-basis F_m is monotone
 * non-decreasing in u_out: F0 slope rho, F1 slope 3 rho / 4, F=0 slope 0;
 * u_out_i decreases as v_F_n rises; u_out_j increases as v_F_n rises);
 * bisection in cbe_face_solve_v_F_normal converges to the unique zero.
 * K==0 (rho-clamped-inactive) rows contribute 0 by construction.
 * -------------------------------------------------------------------------- */
KOKKOS_INLINE_FUNCTION
double cbe_face_mass_residual_per_unit_area(
    double v_F_n,
    const double v_alpha_n_i[CBE_INTEGRATOR_NBASIS],
    const double v_alpha_n_j[CBE_INTEGRATOR_NBASIS],
    const double K_i[CBE_INTEGRATOR_NBASIS],
    const double K_j[CBE_INTEGRATOR_NBASIS],
    const double c_x_i[CBE_INTEGRATOR_NBASIS],
    const double c_x_j[CBE_INTEGRATOR_NBASIS],
    const double shp_i[CBE_INTEGRATOR_NBASIS],
    const double shp_j[CBE_INTEGRATOR_NBASIS])
{
    double r = 0;
    for(int m=0; m<CBE_INTEGRATOR_NBASIS; m++) {
        const double u_out_i = v_alpha_n_i[m] - v_F_n;
        const double u_out_j = v_F_n - v_alpha_n_j[m];
        r += cbe_face_flux_scalars(K_i[m], u_out_i, c_x_i[m], shp_i[m]).F_m;
        r -= cbe_face_flux_scalars(K_j[m], u_out_j, c_x_j[m], shp_j[m]).F_m;
    }
    return r;
}


/* Bisection root-find for v_F_n with bracket-widen-up-to-4x and explicit
 * fallback flagged via bracket_ok_out=0. Uses bisection (not Brent) for
 * device portability. Scale-aware termination: stop when (hi-lo) drops below
 * tol_abs + tol_rel * max(|lo|,|hi|), so high-velocity (cosmological)
 * brackets reach machine-eps relative precision rather than absolute
 * 1e-12. Iteration cap = 60.
 * NO silent midpoint -- on bracket failure the caller's analytic
 * fallback v_F is used and bracket_fail_count is incremented. */
KOKKOS_INLINE_FUNCTION
double cbe_face_solve_v_F_normal(
    const double v_alpha_n_i[CBE_INTEGRATOR_NBASIS],
    const double v_alpha_n_j[CBE_INTEGRATOR_NBASIS],
    const double K_i[CBE_INTEGRATOR_NBASIS],
    const double K_j[CBE_INTEGRATOR_NBASIS],
    const double c_x_i[CBE_INTEGRATOR_NBASIS],
    const double c_x_j[CBE_INTEGRATOR_NBASIS],
    const double shp_i[CBE_INTEGRATOR_NBASIS],
    const double shp_j[CBE_INTEGRATOR_NBASIS],
    double v_F_lo, double v_F_hi,
    double fallback_v_F_n,
    int *bracket_ok_out)
{
    double lo = v_F_lo, hi = v_F_hi;
    double f_lo = cbe_face_mass_residual_per_unit_area(lo, v_alpha_n_i, v_alpha_n_j, K_i, K_j, c_x_i, c_x_j, shp_i, shp_j);
    double f_hi = cbe_face_mass_residual_per_unit_area(hi, v_alpha_n_i, v_alpha_n_j, K_i, K_j, c_x_i, c_x_j, shp_i, shp_j);
    int bracketed = (f_lo * f_hi <= 0) ? 1 : 0;
    for(int widen = 0; widen < 4 && !bracketed; widen++) {
        double mid  = 0.5 * (lo + hi);
        double half = 4.0 * 0.5 * (hi - lo);
        lo = mid - half; hi = mid + half;
        f_lo = cbe_face_mass_residual_per_unit_area(lo, v_alpha_n_i, v_alpha_n_j, K_i, K_j, c_x_i, c_x_j, shp_i, shp_j);
        f_hi = cbe_face_mass_residual_per_unit_area(hi, v_alpha_n_i, v_alpha_n_j, K_i, K_j, c_x_i, c_x_j, shp_i, shp_j);
        if(f_lo * f_hi <= 0) { bracketed = 1; break; }
    }
    if(!bracketed) {
        *bracket_ok_out = 0;
        return fallback_v_F_n;
    }
    *bracket_ok_out = 1;
    /* tol_rel = 1e-14: the strict-root-found
     * policy means the per-face mass residual at v_F is bounded by
     * |F_m'(v_F)| * (hi - lo), and |F_m'| ~ sum of active basis K's
     * times Face_Area_Norm. For Hernquist v_F bracket scale ~200 the
     * 1e-12 rel tol left residuals at ~1e-10 (above the col-2 <= 1e-11
     * gate); 1e-14 brings them solidly below. Extra iterations are cheap
     * vs the flux loop. 60-iter cap still allows convergence: 2^60 >> any
     * physically plausible width / 1e-14. */
    const double tol_abs = 1e-12;
    const double tol_rel = 1e-14;
    for(int it=0; it<60; it++) {
        double scale = DMAX(fabs(lo), fabs(hi));
        if((hi - lo) <= tol_abs + tol_rel * scale) break;
        double mid = 0.5 * (lo + hi);
        double f_mid = cbe_face_mass_residual_per_unit_area(mid, v_alpha_n_i, v_alpha_n_j, K_i, K_j, c_x_i, c_x_j, shp_i, shp_j);
        if(f_lo * f_mid <= 0) { hi = mid; f_hi = f_mid; }
        else                  { lo = mid; f_lo = f_mid; }
    }
    return 0.5 * (lo + hi);
}




/* --------------------------------------------------------------------------
 * SSOT conversion from stored basis-frame moments to "flux-frame" Q.
 * One helper used by BOTH the gradient pass and the per-pair reconstruction
 * so they cannot drift apart on cf_a3inv / cf_atime / NMOMENTS handling.
 *
 * Output (note: in this codebase `cf_a3inv * density_code` = physical
 * density in code units, NOT a comoving-frame density — the `a3inv` factor
 * turns the comoving-volume cell-integrated U into a physical-frame density.):
 *   Q[m][0]    = physical-frame mass density of basis m   (code units)
 *   Q[m][1..3] = physical-frame momentum density          = Q[m][0]*v_phys
 *   Q[m][4..9] = physical-frame stress density (only when NMOMENTS==10;
 *                the 3D-second-moment fence in precompiler_logic.h
 *                ensures the 3D layout [4]/[5]/[6]=diag,
 *                [7]/[8]/[9]=off-diag holds).
 *
 * "Flux-frame" = physical-frame momentum baked in (v_phys = Vel/cf_atime
 * folded into the [1..3] slots so cbe_flux_tophat_vacuum's u_out matches
 * v_phys directly). NOT a generic U/V conversion. */
KOKKOS_INLINE_FUNCTION
void cbe_build_flux_frame_Q_from_stored_moments(
    const double U[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS],
    const double Vel_code[3],
    double V_i,
    double cf_a3inv,
    double cf_atime,
    double Q_out[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS])
{
    double inv_V = 1.0 / DMAX(V_i, MIN_REAL_NUMBER);
    double inv_a = 1.0 / cf_atime;
    for(int m=0; m<CBE_INTEGRATOR_NBASIS; m++) {
        for(int k=0; k<CBE_INTEGRATOR_NMOMENTS; k++) {
            Q_out[m][k] = U[m][k] * inv_V * cf_a3inv;
        }
#if defined(CBE_INTEGRATOR_HEATFLUX)
        /* Relative -> absolute contracted-third-moment boost (SSOT convention,
         * cbe_moment_algebra.h): Q_abs_k = Q_rel_k + 2 T_rel_kj V_j + V_k trT_rel
         * + |V|^2 p_rel_k + 2 V_k (V.p_rel) + m V_k |V|^2. Reads the STILL-RELATIVE
         * p and T slots, so it MUST run BEFORE the stress + momentum boosts below.
         * Makes the flux-frame Q slots the raw absolute contracted third moment
         * (H_k = m<v_k |v|^2>), which cbe_moments_to_primitives_row + the F_Q flux
         * consume as absolute. V is the SAME Vel_code*inv_a used everywhere here. */
        {
            const double rho = Q_out[m][0];
            double V_act[3] = {0,0,0}, p_rel[3] = {0,0,0};
            double T_rel[3][3]; cbe_basis_T_load_active(Q_out[m], T_rel);
            double trT = 0.0, V2 = 0.0, Vp = 0.0;
            for(int a=0; a<NUMDIMS; a++) {
                V_act[a] = Vel_code[a] * inv_a;
                p_rel[a] = cbe_basis_p_r(Q_out[m], a);
                trT += T_rel[a][a]; V2 += V_act[a]*V_act[a]; Vp += V_act[a]*p_rel[a];
            }
            for(int k=0; k<NUMDIMS; k++) {
                double TdotV = 0.0;
                for(int j=0; j<NUMDIMS; j++) TdotV += T_rel[k][j] * V_act[j];
                cbe_basis_q_a(Q_out[m], k,
                    2.0*TdotV + V_act[k]*trT + V2*p_rel[k]
                    + 2.0*V_act[k]*Vp + rho*V_act[k]*V2);
            }
        }
#endif
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
        /* Relative-frame stress boost. Storage convention:
         *    p_rel = m * (v_phys - V)
         *    T_rel = m * <(v_phys - V) (v_phys - V)>
         * where V is the mesh-generating-point velocity. The flux solver
         * consumes raw absolute-frame T_abs, related by
         *    T_abs = T_rel + V (x) p_rel + p_rel (x) V + m * V (x) V
         *
         * V here is the SAME Vel_code[a]*inv_a used by the momentum boost
         * below — the FLUX-frame velocity scaling matches the existing
         * momentum-slot convention. p_rel comes from Q_out[m][1..NUMDIMS]
         * BEFORE the momentum boost runs (captured here). The stress boost
         * MUST precede the momentum boost: it reads p_rel from the still-
         * relative-frame momentum slots. */
        {
            const double rho = Q_out[m][0];
            double V_act[3]    = {0,0,0};
            double p_rel_act[3] = {0,0,0};
            for(int a=0; a<NUMDIMS; a++) {
                V_act[a]    = Vel_code[a] * inv_a;
                p_rel_act[a] = cbe_basis_p_r(Q_out[m], a);   /* pre-boost */
            }
            for(int a=0; a<NUMDIMS; a++) {
                /* Diagonal: T_abs_aa = T_rel_aa + 2*V_a*p_rel_a + rho*V_a*V_a. */
                cbe_basis_T_w(Q_out[m], a, a,
                    cbe_basis_T_r(Q_out[m], a, a)
                    + 2.0 * V_act[a] * p_rel_act[a]
                    + rho * V_act[a] * V_act[a]);
                for(int b=a+1; b<NUMDIMS; b++) {
                    /* Off-diagonal: T_abs_ab = T_rel_ab + V_a*p_rel_b
                     *                        + V_b*p_rel_a + rho*V_a*V_b. */
                    cbe_basis_T_w(Q_out[m], a, b,
                        cbe_basis_T_r(Q_out[m], a, b)
                        + V_act[a] * p_rel_act[b]
                        + V_act[b] * p_rel_act[a]
                        + rho * V_act[a] * V_act[b]);
                }
            }
        }
#endif
        /* Velocity boost on the momentum slots [1..NUMDIMS]. cbe_basis_p_a
         * is a no-op for a >= NUMDIMS so the active-only contract holds for
         * any NUMDIMS. Must run AFTER the stress boost above (which reads
         * the still-relative-frame momentum slots). */
        for(int a=0; a<NUMDIMS; a++) {
            cbe_basis_p_a(Q_out[m], a, Q_out[m][0] * Vel_code[a] * inv_a);
        }
    }
}

/* Convert extensive absolute canonical moments, w=a v_pec, to physical
 * per-volume moments for a face solve. */
KOKKOS_INLINE_FUNCTION
void cbe_build_flux_frame_Q_from_canonical_moments(
    const double U[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS],
    double V_com,
    double cf_a3inv,
    double cf_atime,
    double Q_out[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS])
{
    const double density_scale = cf_a3inv / DMAX(V_com, MIN_REAL_NUMBER);
    const double inv_a = 1.0 / cf_atime;
    for(int m = 0; m < CBE_INTEGRATOR_NBASIS; m++) {
        Q_out[m][0] = U[m][0] * density_scale;
        for(int a = 0; a < NUMDIMS; a++)
            cbe_basis_p_w(Q_out[m], a, cbe_basis_p_r(U[m], a) * density_scale * inv_a);
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
        const double stress_scale = density_scale * inv_a * inv_a;
        for(int a = 0; a < NUMDIMS; a++)
            for(int b = a; b < NUMDIMS; b++)
                cbe_basis_T_w(Q_out[m], a, b, cbe_basis_T_r(U[m], a, b) * stress_scale);
#endif
#if defined(CBE_INTEGRATOR_HEATFLUX)
        const double heat_scale = density_scale * inv_a * inv_a * inv_a;
        for(int a = 0; a < NUMDIMS; a++)
            cbe_basis_q_w(Q_out[m], a, cbe_basis_q_r(U[m], a) * heat_scale);
#endif
    }
}


/* Symmetric 3x3 SSOT realizability machinery.
 *
 * The three helpers below provide the canonical PSD predicate + projection
 * for CBE basis rows, shared by the cone limiter, the face-state
 * Q-clamp, and the cell-state drift-kick repair. Storage convention: raw
 * moment slots [4..9] hold T_kl = m * R_kl = m * (S_kl + v_k v_l) (raw
 * second-moment density). Central stress S_kl = R_kl - v_k v_l is built
 * locally by the raw-row wrapper before projection.
 *
 * The raw-row wrapper does the raw <-> central conversion correctly (a
 * subtlety: passing raw R slots to a central-S API applies an effective
 * floor CBE_SPD_RELATIVE_FLOOR * trace(raw R) ~ 1e-12 * m * (trace(S) +
 * v_bulk^2), a hidden bulk-KE floor on stress). The core projection takes
 * an explicit eigenvalue_floor argument so each caller picks its own policy.
 */


/* SSOT 3x3 symmetric PSD test via all principal minors. Returns true iff
 * every principal minor of M is >= -eps_tol * scale, where scale is the
 * natural amplitude for each minor order (trace for diagonal, trace^2 for
 * 2x2, trace^3 for det). eps_tol = 0 gives strict Sylvester-style PSD;
 * eps_tol > 0 absorbs FP-scale near-zero negative roundoff. Cone limiter
 * uses 0 (strict); cell-state repair uses 1e-12. */
KOKKOS_INLINE_FUNCTION
bool cbe_sym3x3_all_principal_minors_nonneg(const double M[3][3], double eps_tol)
{
    const double trace_pos = DMAX(M[0][0] + M[1][1] + M[2][2], MIN_REAL_NUMBER);
    const double eps_diag  = eps_tol * trace_pos;
    const double eps_2x2   = eps_tol * trace_pos * trace_pos;
    const double eps_det   = eps_tol * trace_pos * trace_pos * trace_pos;
    if(M[0][0] < -eps_diag) return false;
    if(M[1][1] < -eps_diag) return false;
    if(M[2][2] < -eps_diag) return false;
    if(M[0][0]*M[1][1] - M[0][1]*M[0][1] < -eps_2x2) return false;
    if(M[0][0]*M[2][2] - M[0][2]*M[0][2] < -eps_2x2) return false;
    if(M[1][1]*M[2][2] - M[1][2]*M[1][2] < -eps_2x2) return false;
    const double det = M[0][0] * (M[1][1]*M[2][2] - M[1][2]*M[1][2])
                     - M[0][1] * (M[0][1]*M[2][2] - M[1][2]*M[0][2])
                     + M[0][2] * (M[0][1]*M[1][2] - M[1][1]*M[0][2]);
    return (det >= -eps_det);
}

KOKKOS_INLINE_FUNCTION
static double cbe_bj_phi_pair_scaled(double dQ, double predicted, double scale,
                                     double oppsign_tol = 0.0)
{
    if(!isfinite(dQ) || !isfinite(predicted) || !isfinite(scale)) return 0.0;
    const double tol = fabs(scale) * 1e-14 + MIN_REAL_NUMBER;
    if(fabs(predicted) <= tol) return 1.0;
    if(fabs(dQ) <= tol) return 0.0;
    const double ratio = dQ / predicted;
    if(!isfinite(ratio)) return 0.0;
    if(ratio < 0.0) {
        if(oppsign_tol > 0.0 && fabs(predicted) < oppsign_tol * fabs(scale)) return 1.0;
        return 0.0;
    }
    return ratio > 1.0 ? 1.0 : ratio;
}

KOKKOS_INLINE_FUNCTION
static bool cbe_S_psd_at_phi(const double S_i[3][3],
                              const double S_delta[3][3], double phi)
{
    double S_face[3][3];
    for(int a = 0; a < 3; a++)
        for(int b = 0; b < 3; b++) S_face[a][b] = S_i[a][b] + phi * S_delta[a][b];
    return cbe_symNxN_active_principal_minors_nonneg(S_face, 0.0);
}

KOKKOS_INLINE_FUNCTION
static double cbe_S_psd_phi_bisect(const double S_i[3][3],
                                    const double S_delta[3][3], double phi_upper)
{
    if(!(phi_upper > 0) || !cbe_S_psd_at_phi(S_i, S_delta, 0.0)) return 0;
    if(cbe_S_psd_at_phi(S_i, S_delta, phi_upper)) return phi_upper;
    double lo = 0, hi = phi_upper;
    for(int it = 0; it < 60; it++) {
        if((hi - lo) <= 1e-14 + 1e-14 * DMAX(fabs(lo), fabs(hi))) break;
        const double mid = 0.5 * (lo + hi);
        if(cbe_S_psd_at_phi(S_i, S_delta, mid)) lo = mid; else hi = mid;
    }
    return lo;
}


/* SSOT realizability predicate for a CBE basis row in raw-slot layout.
 * A row is realizable iff m > 0 AND (NMOMENTS >= 7) M = m*T - p p^T is PSD,
 * where T_kl = U_row[4..9] are the raw second-moment density slots and
 * the PSD test uses cbe_sym3x3_all_principal_minors_nonneg with eps_tol.
 * (Note the M expression: M = m * R_kl * m - p_k p_l = T_kl * m - p_k p_l
 *  with T_kl = m * R_kl already, so M = T_kl * m - p p^T as written.)
 *
 * Consumers: cone limiter (strict, eps_tol = 0); cell-state repair
 * (FP-scale, eps_tol = CBE_REPAIR_EPS_M_REL). */
KOKKOS_INLINE_FUNCTION
bool cbe_basis_row_is_realizable(
    const double Q_row[CBE_INTEGRATOR_NMOMENTS], double eps_tol)
{
    if(!(Q_row[0] > 0) || !isfinite(Q_row[0])) return false;
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
    {
        /* Active-dim realizability: M = T * m - p p^T on the upper-left
         * NUMDIMS x NUMDIMS block (zero-padded outside). T loaded via the
         * stress helper so the slot layout is correct for any NUMDIMS;
         * the predicate checks principal minors only of the active block. */
        const double m = Q_row[0];
        double p[3]; cbe_basis_p_load_3(Q_row, p);
        double T[3][3]; cbe_basis_T_load_active(Q_row, T);
        double M[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
        for(int a=0; a<NUMDIMS; a++) {
            M[a][a] = T[a][a] * m - p[a]*p[a];
            for(int b=a+1; b<NUMDIMS; b++) {
                const double off = T[a][b] * m - p[a]*p[b];
                M[a][b] = off; M[b][a] = off;
            }
        }
        if(!cbe_symNxN_active_principal_minors_nonneg(M, eps_tol)) return false;
    }
#endif
    return true;
}


/* Realizability test on a PRIMITIVE row (ρ, v_k, S_kl). Equivalent to the
 * moment-row test cbe_basis_row_is_realizable via the identity
 *     ρ·T − p·p = ρ²·S
 * so checking ρ > floor + S PSD on primitives is exactly checking
 * ρ > 0 + (m·T − p·p) PSD on moments — no cancellation between p² and ρ·T.
 *
 * Active dim: NMOMENTS=2 (cold) tests only ρ > floor. NMOMENTS=3 (1D
 * SECONDMOMENT) tests ρ > floor AND S_xx >= 0. NMOMENTS=10 (3D) tests
 * ρ > floor AND S_3x3 PSD via the active principal-minor chain.
 *
 * Used by the primitive-gradient swap's row-scalar cone limiter. The
 * ρ-edge is strict `>` to match the existing active-density predicate
 * cbe_clamp_face_Q uses (see cbe_rho_active_floor()). Distinct from
 * cbe_basis_row_is_realizable which still operates on moment rows
 * (drift-kick cell-state repair, free-slot bookkeeping). The stress
 * block is loaded via cbe_basis_T_load_active using the same slot
 * indexing as moment rows — the primitive slot layout was designed
 * to match by construction (slot 1+NUMDIMS+... stores S_kl rather
 * than T_kl, with identical (k,l) packing). */
KOKKOS_INLINE_FUNCTION
bool cbe_primitive_row_is_realizable(
    const double prim_row[CBE_INTEGRATOR_NMOMENTS], double eps_tol)
{
    if(!(prim_row[0] > cbe_rho_active_floor()) || !isfinite(prim_row[0])) return false;
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
    double S[3][3];
    cbe_basis_T_load_active(prim_row, S);
    if(!cbe_symNxN_active_principal_minors_nonneg(S, eps_tol)) return false;
#else
    (void)eps_tol;
#endif
    return true;
}


/* CORE: symmetric 3x3 PSD projection of a CENTRAL stress tensor. Operates
 * in-place on the 6-vector S = [Sxx, Syy, Szz, Sxy, Sxz, Syz] (NOT a raw
 * moment row — use cbe_basis_row_project_central_stress_to_PSD for that).
 * Returns true iff S was modified.
 *
 * Algorithm: 6 fixed Jacobi sweeps to diagonalize, clamp eigenvalues to
 * max(lambda_k, eigenvalue_floor), reconstruct S = V * diag(lambda) * V^T.
 *
 * eigenvalue_floor: caller-supplied. Pass 0 for true PSD projection
 * (cell-state repair); pass CBE_SPD_RELATIVE_FLOOR * trace_central_S_pos
 * for the face-clamp floor policy (computed from trace(central S), NOT
 * trace(raw R)).
 *
 * Degenerate-input fallback: fires ONLY when input is non-finite (NaN/Inf
 * in any S slot). trace_before <= 0 with finite entries is a legitimate
 * central state to project (cold flows naturally give central S near or
 * below zero) — Jacobi handles it, no isotropic-MIN_REAL injection. */
KOKKOS_INLINE_FUNCTION
bool cbe_project_central_S_to_PSD(double S[6], double eigenvalue_floor,
                                  double *dT_out)
{
    /* Layout: [0]=Sxx, [1]=Syy, [2]=Szz, [3]=Sxy, [4]=Sxz, [5]=Syz. */
    double trace_before = S[0] + S[1] + S[2];

    /* Degenerate-input fallback (non-finite only). Off-diagonal NaN check
     * is load-bearing (Jacobi propagates NaN through eigenvalues
     * silently). */
    bool all_finite = true;
    for(int q = 0; q < 6; q++) { if(!isfinite(S[q])) { all_finite = false; break; } }
    if(!all_finite || !isfinite(trace_before)) {
        S[0] = MIN_REAL_NUMBER; S[1] = MIN_REAL_NUMBER; S[2] = MIN_REAL_NUMBER;
        S[3] = 0.0; S[4] = 0.0; S[5] = 0.0;
        if(dT_out) *dT_out = 3.0 * MIN_REAL_NUMBER;
        return true;
    }

    /* Full 3x3 symmetric matrix A + identity eigenvector matrix V. */
    double A[3][3] = {{S[0], S[3], S[4]},
                      {S[3], S[1], S[5]},
                      {S[4], S[5], S[2]}};
    double V[3][3] = {{1.0, 0.0, 0.0},
                      {0.0, 1.0, 0.0},
                      {0.0, 0.0, 1.0}};

    /* 6 fixed Jacobi sweeps over the three off-diagonal positions. */
    for(int sweep = 0; sweep < 6; sweep++) {
        for(int pq = 0; pq < 3; pq++) {
            int p, q;
            if     (pq == 0) { p = 0; q = 1; }
            else if(pq == 1) { p = 0; q = 2; }
            else             { p = 1; q = 2; }
            double Apq = A[p][q];
            if(fabs(Apq) < 1.0e-300) continue;
            double theta = (A[q][q] - A[p][p]) / (2.0 * Apq);
            double t;
            if(fabs(theta) > 1.0e15) {
                t = 0.5 / theta;
            } else {
                double sgn = (theta >= 0) ? 1.0 : -1.0;
                t = sgn / (fabs(theta) + sqrt(theta*theta + 1.0));
            }
            double c   = 1.0 / sqrt(1.0 + t*t);
            double s   = t * c;
            double tau = s / (1.0 + c);
            /* Rotate A[p][p], A[q][q], A[p][q]. */
            A[p][p] -= t * Apq;
            A[q][q] += t * Apq;
            A[p][q] = 0.0; A[q][p] = 0.0;
            /* Rotate the remaining row/column r (the one not in {p,q}). */
            for(int r = 0; r < 3; r++) {
                if(r == p || r == q) continue;
                double Arp = A[r][p];
                double Arq = A[r][q];
                A[r][p] = Arp - s * (Arq + tau * Arp);
                A[r][q] = Arq + s * (Arp - tau * Arq);
                A[p][r] = A[r][p];
                A[q][r] = A[r][q];
            }
            /* Rotate eigenvector matrix V. */
            for(int r = 0; r < 3; r++) {
                double Vrp = V[r][p];
                double Vrq = V[r][q];
                V[r][p] = Vrp - s * (Vrq + tau * Vrp);
                V[r][q] = Vrq + s * (Vrp - tau * Vrq);
            }
        }
    }

    /* Eigenvalues = diagonal of converged A. Floor with caller-supplied
     * eigenvalue_floor (was: CBE_SPD_RELATIVE_FLOOR * trace_pos baked-in). */
    double lambda[3] = {A[0][0], A[1][1], A[2][2]};
    bool floored = false;
    for(int k = 0; k < 3; k++) {
        if(lambda[k] < eigenvalue_floor) { lambda[k] = eigenvalue_floor; floored = true; }
    }
    if(!floored) {
        /* Already SPD within floor — no modification, no diagnostic increment. */
        if(dT_out) *dT_out = 0.0;
        return false;
    }

    /* Reconstruct S = V * diag(lambda) * V^T (symmetric, store upper). */
    double M[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    for(int i = 0; i < 3; i++) {
        for(int j = i; j < 3; j++) {
            double sum = 0.0;
            for(int k = 0; k < 3; k++) sum += lambda[k] * V[i][k] * V[j][k];
            M[i][j] = sum; M[j][i] = sum;
        }
    }
    S[0] = M[0][0]; S[1] = M[1][1]; S[2] = M[2][2];
    S[3] = M[0][1]; S[4] = M[0][2]; S[5] = M[1][2];

    /* dT enforcement: eigenvalue floor only adds to the trace by
     * construction (>= 0); roundoff in V*diag(lambda)*V^T may produce a
     * tiny negative residual when the floor fires on only one eigenvalue;
     * clamp to 0 to preserve the col-8 invariant. */
    double dT = (M[0][0] + M[1][1] + M[2][2]) - trace_before;
    if(!isfinite(dT) || dT < 0.0) dT = 0.0;
    if(dT_out) *dT_out = dT;
    return true;
}


/* RAW-ROW WRAPPER: takes a CBE raw moment row, converts to central S,
 * projects via cbe_project_central_S_to_PSD, rebuilds raw slots.
 *
 * U_row layout: slots [0..9] = (m, p_x, p_y, p_z, T_xx, T_yy, T_zz,
 * T_xy, T_xz, T_yz) with T_kl = m * R_kl raw second-moment density.
 * Central stress S_kl = R_kl - v_k v_l = T_kl / m - v_k v_l where v = p/m.
 * On modification, rebuilds T_kl_new = m * (S_kl_repaired + v_k v_l).
 *
 * Named explicitly around "raw moment row" to prevent passing raw slots to
 * a central-S-only API. dT_out is the raw-slot trace delta = m * (central-dT),
 * preserving the dP_sum / dT_sum accumulator semantic wired into
 * cbe_diagnostics col-8.
 *
 * SECONDMOMENT-gated; operates on the active D x D stress block via the
 * active-dimensional helpers. Inactive rows/cols stay at zero; PSD
 * projection only floors active eigenvalues. */
KOKKOS_INLINE_FUNCTION
bool cbe_basis_row_project_central_stress_to_PSD(
    double U_row[CBE_INTEGRATOR_NMOMENTS],
    double eigenvalue_floor,
    double *dT_out)
{
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
    /* Mass-positivity guard: m <= 0 means v = p/m undefined; caller is
     * responsible for rho-clamping upstream (cbe_clamp_face_Q does so via
     * Q_face[m][0] <= MIN_REAL_NUMBER row-zeroing; the cell-state repair's
     * corrupt-cell guard does so at Step 0). Treat as no-op here. */
    if(!(U_row[0] > 0) || !isfinite(U_row[0])) {
        if(dT_out) *dT_out = 0;
        return false;
    }
    const double m     = U_row[0];
    const double inv_m = 1.0 / m;
    double v[3]; cbe_basis_v_load_3(U_row, v);

    /* Central stress S = T/m - v v^T on the active block. Inactive entries
     * are exactly zero on entry to the projection (cbe_basis_T_load_active_scaled
     * zeros above NUMDIMS, and the v[k]*v[l] correction is only applied
     * on the active loop). */
    double S[3][3];
    cbe_basis_T_load_active_scaled(U_row, inv_m, S);
    for(int a=0; a<NUMDIMS; a++) {
        S[a][a] -= v[a]*v[a];
        for(int b=a+1; b<NUMDIMS; b++) {
            const double off = S[a][b] - v[a]*v[b];
            S[a][b] = off; S[b][a] = off;
        }
    }

    double dT_central = 0;
    bool modified = cbe_project_central_S_active_to_PSD(S, eigenvalue_floor, &dT_central);

    if(modified) {
        /* Rebuild raw slots: T_kl = m * (S_kl + v_k v_l) on active block. */
        for(int a=0; a<NUMDIMS; a++) {
            U_row[cbe_T_idx(a, a)] = m * (S[a][a] + v[a]*v[a]);
            for(int b=a+1; b<NUMDIMS; b++)
                U_row[cbe_T_idx(a, b)] = m * (S[a][b] + v[a]*v[b]);
        }
    }
    if(dT_out) *dT_out = dT_central * m;   /* raw-slot trace delta */
    return modified;
#else
    /* SECONDMOMENT not active: nothing to project. */
    (void)U_row; (void)eigenvalue_floor;
    if(dT_out) *dT_out = 0;
    return false;
#endif
}


/* Density-only face-Q clamp + counter. For each
 * basis with Q_face[m][0] <= MIN_REAL_NUMBER, zero the ENTIRE basis row.
 * Rationale: leaving nonzero momentum/stress at zero density would crash
 * cbe_flux_tophat_vacuum's inv_rho = 1/moments[0] divide. Zeroing the row
 * marks the basis inactive at this face -- the downstream cbe_face_K_and_vn
 * helper gives it K=0, v_n=0 so it contributes nothing to the residual or
 * the flux loop.
 *
 * Also performs face-state SPD enforcement on the stress block of each
 * rho-active basis row via the raw-row wrapper
 * cbe_basis_row_project_central_stress_to_PSD, which correctly converts
 * raw <-> central. The eigenvalue floor is computed from trace(central S)
 * — NOT trace(raw R) which secretly includes the bulk-KE contribution
 * v_bulk^2 and would act as a hidden physical floor. In cold flows the
 * floor magnitude is thus much smaller (1e-12 * trace_central_S vs
 * 1e-12 * (trace_central_S + v_bulk^2) when bulk kinetic dominates).
 *
 * SECONDMOMENT-gated: the stress block runs in any dimension under
 * SECONDMOMENT; trace and projection helpers loop over active NUMDIMS so
 * 1D/2D warm physics participates correctly. */
KOKKOS_INLINE_FUNCTION
void cbe_clamp_face_Q(
    double Qface[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS],
    long long *rho_clamp_count,
    long long *S_clamp_count)
{
#if defined(CBE_INTEGRATOR_STRICT_FACE_SPD_GUARD) && defined(CBE_INTEGRATOR_SECONDMOMENT)
    /* Strict post-clamp face-state realizability guard. Default OFF;
     * enabled by adding CBE_INTEGRATOR_STRICT_FACE_SPD_GUARD to Config.sh.
     * Only meaningful under SECONDMOMENT -- without stress storage,
     * realizability reduces to mass-positivity which the rho>MIN_REAL_NUMBER
     * branch already enforces. Surfaces post-clamp non-realizability that
     * survives the rho-zero branch + the eigenvalue-floor projection --
     * with the cone limiter upstream this should NEVER fire at
     * non-roundoff amplitude. printf-only + once-per-call latch (the print
     * is device-safe; fflush/endrun are intentionally NOT used here, they
     * are host-only functions). */
    bool printed_failure = false;
#endif
    for(int m=0; m<CBE_INTEGRATOR_NBASIS; m++) {
        if(Qface[m][0] <= MIN_REAL_NUMBER) {
            for(int k=0; k<CBE_INTEGRATOR_NMOMENTS; k++) Qface[m][k] = 0.0;
            if(rho_clamp_count) (*rho_clamp_count)++;
        }
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
        else {
            /* Eigenvalue floor from active central-S trace. Active block
             * only -- the prior 3D-hardcoded sum [4]+[5]+[6] silently set
             * a floor proportional to inactive (y/z) diagonals in low-D.
             * Mass-positivity guarded above (Qface[m][0] > MIN_REAL_NUMBER). */
            const double m_face = Qface[m][0];
            const double inv_m  = 1.0 / m_face;
            double v[3]; cbe_basis_v_load_3(Qface[m], v);
            double v_dot_v = 0.0;
            for(int a=0; a<NUMDIMS; a++) v_dot_v += v[a]*v[a];
            const double trace_R_active  = cbe_basis_T_trace_active(Qface[m], inv_m);
            const double trace_S_central = trace_R_active - v_dot_v;
            const double trace_S_pos     = DMAX(trace_S_central, MIN_REAL_NUMBER);
            const double eigenvalue_floor = CBE_SPD_RELATIVE_FLOOR * trace_S_pos;
            double dT_dump = 0.0;
#if defined(CBE_INTEGRATOR_HEATFLUX)
            double prim_pre[CBE_INTEGRATOR_NMOMENTS];
            cbe_moments_to_primitives_row(Qface[m], prim_pre);
#endif
            if(cbe_basis_row_project_central_stress_to_PSD(Qface[m], eigenvalue_floor,
                                                            &dT_dump)) {
#if defined(CBE_INTEGRATOR_HEATFLUX)
                double prim_post[CBE_INTEGRATOR_NMOMENTS];
                cbe_moments_to_primitives_row(Qface[m], prim_post);
                for(int k=0; k<NUMDIMS; k++) cbe_basis_q_w(prim_post, k, cbe_basis_q_r(prim_pre, k));
                cbe_primitives_to_moments_row(prim_post, Qface[m]);
#endif
                if(S_clamp_count) (*S_clamp_count)++;
            }
        }
#endif
#if defined(CBE_INTEGRATOR_STRICT_FACE_SPD_GUARD) && defined(CBE_INTEGRATOR_SECONDMOMENT)
        /* Two-tier tolerant check on rho-active rows (rho-clamped rows were
         * zeroed above and trivially pass). Strict eps=0 then tolerant eps=
         * CBE_REPAIR_EPS_M_REL. Only fail-of-both is reported (filters FP
         * eigenvalue noise). */
        if(!printed_failure && Qface[m][0] > MIN_REAL_NUMBER) {
            if(!cbe_basis_row_is_realizable(Qface[m], /*eps_tol=*/ 0.0)
               && !cbe_basis_row_is_realizable(Qface[m], CBE_REPAIR_EPS_M_REL)) {
                const double m_face_g = Qface[m][0];
                const double inv_m_g  = 1.0 / m_face_g;
                double v_g[3]; cbe_basis_v_load_3(Qface[m], v_g);
                double v_dot_v_g = 0.0;
                for(int a=0; a<NUMDIMS; a++) v_dot_v_g += v_g[a]*v_g[a];
                const double trR_g  = cbe_basis_T_trace_active(Qface[m], inv_m_g);
                const double trSc_g = trR_g - v_dot_v_g;
                /* Device-safe printf; no fflush/endrun (host-only fns) here. */
                printf("[CBE strict face guard] post-clamp non-realizable: "
                       "basis=%d m=%.3e trace_S_central=%.3e v.v=%.3e\n",
                       m, m_face_g, trSc_g, v_dot_v_g);
                printed_failure = true;
            }
        }
#endif
    }
}


#if defined(CBE_INTEGRATOR_HEATFLUX)
/* Per-basis normal skew from the anisotropic regularized rank-3 closure:
 * (trS I+2S)lambda=qtilde and shat=3(lambda.n_out)/sigma_x.
 *
 * n_sign: orientation of THIS side's outward normal relative to n_hat (+1 for
 * the side whose outward normal is +n_hat, -1 for the opposite side). The skew
 * is ODD under normal reflection, so each side's shape must be tilted in its
 * own outward frame; c_x and the residual's u_out convention are even/handled
 * separately.
 *
 * Guards: cold (c_x<=eps) and near-empty (rho < meff_floor) bases return 0 --
 * the low-mass shat->0 hygiene (m_eff = CBEMassEffFloor * m_cell analog).
 * Result clamped to the family's representable-skew bound (keeps the tilt
 * inversion inside its mathematical acos domain). */
KOKKOS_INLINE_FUNCTION
double cbe_face_normal_skew_from_Qrow(const double row[CBE_INTEGRATOR_NMOMENTS],
                                      const double n_hat[3], double n_sign,
                                      double c_x, double meff_floor)
{
    const double rho = row[0];
    if(!(rho > MIN_REAL_NUMBER) || rho < meff_floor || !(c_x > MIN_REAL_NUMBER)) return 0.0;
    double prim[CBE_INTEGRATOR_NMOMENTS],S[3][3],q[3]={0,0,0},lambda[3];
    cbe_moments_to_primitives_row(row,prim);cbe_basis_T_load_active(prim,S);
    for(int k=0;k<NUMDIMS;k++)q[k]=cbe_basis_q_r(prim,k);
    double worst=0.0;cbe_heatflux_lambda_and_skew(S,q,lambda,&worst);
    const double smax = CBE_SHAT_MAX * (1.0 - 1.0e-9);
    if(worst > smax && worst > MIN_REAL_NUMBER) {
        const double sc = smax / worst;
        for(int k=0;k<NUMDIMS;k++) lambda[k] *= sc;
    }
    double ln=0.0;for(int k=0;k<NUMDIMS;k++)ln+=lambda[k]*n_hat[k];
    const double sigma_x = c_x / 1.7320508075688772;
    const double shat = 3.0*n_sign*ln/sigma_x;
    return (shat < -smax) ? -smax : ((shat > smax) ? smax : shat);
}

/* Arm-native face-shape parameter for a flux-frame row (top-hat: a via the
 * cubic inversion; Gaussian: split-normal r). One SSOT for both the precompute
 * (residual/solve) and cbe_flux_tophat_vacuum, so they never disagree. */
KOKKOS_INLINE_FUNCTION
double cbe_face_shape_param_from_Qrow(const double row[CBE_INTEGRATOR_NMOMENTS],
                                      const double n_hat[3], double n_sign,
                                      double c_x, double meff_floor)
{
    const double shat = cbe_face_normal_skew_from_Qrow(row, n_hat, n_sign, c_x, meff_floor);
#if defined(CBE_INTEGRATOR_RP_GAUSSIAN)
    return cbe_splitnorm_r_from_shat(shat);
#else
    return cbe_tilt_a_from_shat(shat);
#endif
}
#endif /* CBE_INTEGRATOR_HEATFLUX */

/* Guarded face-Q -> (K[m], v_alpha_n[m]) construction for the root-find +
 * theta gate. On rows with Qface[m][0] > eps, this is
 * the standard v = momentum/density projection onto Ahat; on clamped-inactive
 * rows (Qface[m][0]==0 after cbe_clamp_face_Q), it returns K=0, v_n=0 so
 * the residual function and the flux loop both naturally skip the basis.
 * shp[m] = arm-native face-shape skew param (0 unless HEATFLUX), oriented by
 * n_sign = this side's outward-normal sign relative to Ahat (+1 i-side, -1
 * j-side; skew is odd under normal reflection while K/v_n/c_x conventions are
 * unchanged). The m_eff floor freezes shp->0 for near-empty bases (m_b <
 * meff_floor_frac * m_cell, with m_cell = sum_m Qface[m][0] the flux-frame
 * cell density). */
KOKKOS_INLINE_FUNCTION
void cbe_face_K_and_vn_from_Q(
    const double Qface[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS],
    const double Ahat[3],
    double K[CBE_INTEGRATOR_NBASIS],
    double v_alpha_n[CBE_INTEGRATOR_NBASIS],
    double c_x[CBE_INTEGRATOR_NBASIS],
    double shp[CBE_INTEGRATOR_NBASIS],
    double n_sign,
    double meff_floor_frac)
{
    /* Per-basis face state for the vacuum mass-flux residual + flux
     * loop. K = rho (basis density on the face), v_alpha_n = v . Ahat
     * (normal velocity), c_x = sqrt(gamma_e * Ahat.S.Ahat) (normal
     * stress speed, gamma_e = 3). Inactive rows (Qface[m][0] <=
     * MIN_REAL_NUMBER post cbe_clamp_face_Q) zero all outputs so
     * downstream consumers naturally skip them. c_x is computed via the
     * SSOT helper cbe_face_normal_stress_speed_from_Qrow so the wave-speed
     * definition matches what cbe_flux_tophat_vacuum and the residual use. */
#if defined(CBE_INTEGRATOR_HEATFLUX)
    double rho_cell = 0.0;
    for(int m=0; m<CBE_INTEGRATOR_NBASIS; m++)
        if(Qface[m][0] > MIN_REAL_NUMBER) rho_cell += Qface[m][0];
    const double meff_floor = meff_floor_frac * rho_cell;
#else
    (void)n_sign; (void)meff_floor_frac;
#endif
    for(int m=0; m<CBE_INTEGRATOR_NBASIS; m++) {
        if(Qface[m][0] > MIN_REAL_NUMBER) {
            double v_basis[3]; cbe_basis_v_load_3(Qface[m], v_basis);
            v_alpha_n[m] = v_basis[0]*Ahat[0] + v_basis[1]*Ahat[1] + v_basis[2]*Ahat[2];
            K[m]         = Qface[m][0];
            c_x[m]       = cbe_face_normal_stress_speed_from_Qrow(Qface[m], Ahat);
#if defined(CBE_INTEGRATOR_HEATFLUX)
            shp[m]       = cbe_face_shape_param_from_Qrow(Qface[m], Ahat, n_sign, c_x[m], meff_floor);
#else
            shp[m]       = 0.0;
#endif
        } else {
            v_alpha_n[m] = 0.0;
            K[m]         = 0.0;
            c_x[m]       = 0.0;
            shp[m]       = 0.0;
        }
    }
}


/* Branched top-hat vacuum one-sided flux. Per-basis flux on one side of a
 * face, in the SOURCE-side outward frame defined by Area_outward.
 *
 * CONTRACT (caller responsibility, NOT verified inside; device code):
 *   - moments[]      Upwind flux-frame Q (cell or face-reconstructed)
 *                    of the SOURCE basis. Layout: [m, p_x, p_y, p_z,
 *                    R_xx, R_yy, R_zz, R_xy, R_xz, R_yz] for NMOMENTS=10;
 *                    [m, p_x, p_y, p_z, R_xx, R_yy, R_zz] for NMOMENTS=7;
 *                    [m, p_x, p_y, p_z] for NMOMENTS=4. Slots [4..9] are
 *                    RAW second moments R_kl = <v_k v_l>, NOT central
 *                    stress S_kl. Central S = R - v⊗v is built locally.
 *   - vface[3]       Face velocity in code units (typically v_F_normal
 *                    times the canonical face unit normal; tangential
 *                    components are silently ignored by this function
 *                    because they cancel in the n_hat contraction).
 *   - Area_outward   SOURCE-side outward face area vector (NOT
 *                    normalized). For a pair sharing one face:
 *                       i-side call: Area_outward = +Face_Area_Vec
 *                       j-side call: Area_outward = -Face_Area_Vec
 *                    The function does NOT infer orientation from
 *                    sign(vsig) — misuse silently inverts the physics.
 *   - fluxes[]       Output, in Area_outward frame, area-integrated
 *                    (units: [Q] × velocity × area).
 *
 * RETURNS: signal speed (|u_out| + c_x) * |Area_outward|. The full
 * physical wave speed. Caller uses this for CFL and wakeup criteria.
 *
 * BRANCHING: with u_out = (<v> - vface) · n_out and
 * c_x = sqrt(gamma_e * n_out · S · n_out), gamma_e = 3. The per-basis flux
 * coefficients (F_m, pstress, gomega) come from cbe_face_flux_scalars, which
 * selects the scheme via CBE_INTEGRATOR_RP_GAUSSIAN (exact one-sided Gaussian)
 * vs the compact-support top-hat (#else). Top-hat fan:
 *     u_out >= c_x       -> F0 (cold supersonic outflow)
 *     -c_x < u_out < c_x -> warm fan (continuous into F0 at +c_x, into 0 at -c_x)
 *     u_out <= -c_x      -> 0  (no outgoing flux from this basis)
 * Cold limit S->0: c_x->0, warm fan collapses, F0 recovers exactly.
 *
 * DEFENSIVE GUARD: if rho is non-positive or non-finite or A_norm_sq <= 0
 * the function zeros the flux and returns 0. Device-safe (no endrun);
 * caller's clamp helpers should already filter these cases. */

/* Signal-speed prefactor on the normal velocity dispersion in the CBE timestep
 * estimate: vsig = |u_out| + CBE_SIGNAL_SIGMA_PREFAC * sigma_x, with
 * sigma_x = c_x/sqrt(3) = sqrt(n.S.n). Scheme-dependent: the top-hat has a
 * compact support with exact maximum signal speed |u_out| + c_x, i.e. prefactor
 * sqrt(3); the Gaussian tail is formally unbounded and uses a safety factor 3
 * (>= sqrt3). This affects ONLY the returned vsig estimate, not the flux physics. */
#if defined(CBE_INTEGRATOR_RP_GAUSSIAN)
static const double CBE_SIGNAL_SIGMA_PREFAC = 3.0;                  /* Gaussian: safety factor */
#else
static const double CBE_SIGNAL_SIGMA_PREFAC = 1.7320508075688772;  /* top-hat: exact |u|+c_x (sqrt3) */
#endif
KOKKOS_INLINE_FUNCTION
double cbe_flux_tophat_vacuum(const double moments[CBE_INTEGRATOR_NMOMENTS],
                            const double vface[3],
                            const double Area_outward[3],
                            double shp,
                            double fluxes[CBE_INTEGRATOR_NMOMENTS],
                            double meff_floor=0.0)
{
    const double A_norm_sq = Area_outward[0]*Area_outward[0]
                           + Area_outward[1]*Area_outward[1]
                           + Area_outward[2]*Area_outward[2];
    if(!(moments[0] > MIN_REAL_NUMBER) || !isfinite(moments[0]) || !(A_norm_sq > 0)) {
        for(int k=0; k<CBE_INTEGRATOR_NMOMENTS; k++) fluxes[k] = 0;
        return 0;
    }
    const double A_norm  = sqrt(A_norm_sq);
    const double inv_A   = 1.0 / A_norm;
    const double n_hat[3] = { Area_outward[0]*inv_A, Area_outward[1]*inv_A, Area_outward[2]*inv_A };

    const double rho     = moments[0];
    const double inv_rho = 1.0 / rho;
    /* Always-3-vector velocity. Missing components zero-padded so the
     * v.n_hat dot product collapses cleanly to NUMDIMS terms when n_hat
     * has only active components (canonical 1D/2D face normals are
     * axis-aligned; inactive n_hat slots would contribute zero against
     * zero v). */
    double v[3]; cbe_basis_v_load_3(moments, v);
    const double v_n     = v[0]*n_hat[0]    + v[1]*n_hat[1]    + v[2]*n_hat[2];
    const double vF_n    = vface[0]*n_hat[0] + vface[1]*n_hat[1] + vface[2]*n_hat[2];
    const double u_out   = v_n - vF_n;

    /* Central stress contracted with n_hat: S_n_k = (R_kl - v_k v_l) n_hat_l.
     * Active-block only (k,l < NUMDIMS). With the dim-aware layout via
     * cbe_basis_T_load_active_scaled, R inactive entries are exactly zero
     * and v inactive components are zero, so the loop bound here is
     * cosmetic in 3D but load-bearing in 1D/2D where there is no
     * physical y/z stress to contract. c_x from the SSOT scalar helper. */
    double S_n[3] = {0};
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
    {
        double R[3][3];
        cbe_basis_T_load_active_scaled(moments, inv_rho, R);
        for(int k=0; k<NUMDIMS; k++) {
            double s = 0;
            for(int l=0; l<NUMDIMS; l++) s += (R[k][l] - v[k]*v[l]) * n_hat[l];
            S_n[k] = s;
        }
    }
#endif
    const double c_x = cbe_face_normal_stress_speed_from_Qrow(moments, n_hat);

    /* Signal-speed support half-width. Symmetric: CBE_SIGNAL_SIGMA_PREFAC *
     * sigma_x (top-hat sqrt3*sigma_x = c_x; Gaussian 3*sigma_x). Under HEATFLUX
     * the top-hat compact support widens with skew: half-width about the mean
     * = c(1+|a|/3), c = sigma_x/sqrt(var_x(a)); reduces EXACTLY to sqrt3*sigma_x
     * at a=0. The split-normal arm uses its wider side below. */
    double support_hw = CBE_SIGNAL_SIGMA_PREFAC * (c_x * (1.0/1.7320508075688772));
#if defined(CBE_INTEGRATOR_HEATFLUX) && defined(CBE_INTEGRATOR_RP_GAUSSIAN)
    if(c_x > MIN_REAL_NUMBER) {
        const double sigma_x=c_x*(1.0/1.7320508075688772),r=(shp>0.0)?shp:1.0;
        const double c=0.79788456080286535588,d=r-1.0;
        const double s1=1.0/sqrt((1.0-c*c)*d*d+r),s2=r*s1;
        support_hw=sigma_x*(CBE_SIGNAL_SIGMA_PREFAC*DMAX(s1,s2)+fabs(c*(s2-s1)));
    }
#endif
#if defined(CBE_INTEGRATOR_HEATFLUX) && !defined(CBE_INTEGRATOR_RP_GAUSSIAN)
    if(shp != 0.0 && c_x > MIN_REAL_NUMBER) {
        const double a = shp;
        const double var_x = 1.0/3.0 - a*a/9.0;
        const double sigma_x = c_x * (1.0/1.7320508075688772);
        support_hw = sigma_x / sqrt(DMAX(var_x, MIN_REAL_NUMBER)) * (1.0 + fabs(a)/3.0);
    }
#endif

    /* Mass slot + scheme coefficients via the SSOT helper -- bit-identical to
     * what the v_F root-find residual sums over (it calls the same helper), so
     * basis-summed F_m at v_F == 0 exactly implies cell-summed mass
     * conservation, and the deposited flux can never disagree with the root
     * solve on the scheme (top-hat vs Gaussian, set by CBE_INTEGRATOR_RP_GAUSSIAN).
     * F = 0 vacuum branch returns short-circuit (no stress / momentum work). */
    const CbeFaceFluxScalars fs = cbe_face_flux_scalars(rho, u_out, c_x, shp);
    const double F_m_per_area = fs.F_m;
    if(F_m_per_area == 0) {
        for(int k=0; k<CBE_INTEGRATOR_NMOMENTS; k++) fluxes[k] = 0;
        return (fabs(u_out) + support_hw) * A_norm;
    }
    fluxes[0] = F_m_per_area * A_norm;

    /* Pressure (pstress) and intrinsic-stress (gomega) flux coefficients from
     * the same helper. Top-hat: pstress = rho*zeta', gomega = rho*omega'/sigma_x.
     * Gaussian: pstress = rho*Phi, gomega = rho*phi/sigma_x (the S_n⊗S_n term). */
    const double pstress_coef = fs.pstress;
    const double gomega_coef  = fs.gomega;

    /* Momentum: F_p_k = v_k * F_m + pstress_coef * |A| * S_n_k. The flux row
     * has only NUMDIMS momentum slots in low-D builds; cbe_basis_p_w silently
     * drops writes to non-existent y/z slots. The S_n[k] math stays 3-vector
     * so the rotation-invariant cold limit (S=0 → fluxes[k+1] = v[k]*F_m)
     * collapses cleanly to the existing 1D code path with v_y=v_z=0. */
    for(int k=0; k<3; k++) {
        cbe_basis_p_w(fluxes, k, v[k] * fluxes[0] + pstress_coef * A_norm * S_n[k]);
    }

    /* Stress: F_T_ab = R_ab * F_m + pstress_coef * |A| * (v_a S_n_b + S_n_a v_b)
     * + gomega_coef * |A| * S_n_a S_n_b. The S_n⊗S_n term (gomega) is the exact
     * one-sided third-moment / heat-flux piece of the Gaussian flux (the top-hat
     * scheme uses its own compact-support gomega). Active block (a,b < NUMDIMS); the v_a S_n_b + S_n_a v_b
     * sum collapses to 2 v_a S_n_a when a==b. The R_ab * F_m piece carries RAW
     * R; the cross piece uses central S contracted with n_hat (S_n). Writes via
     * cbe_basis_T_w so inactive slots are silently untouched -- no OOB. */
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
    for(int a=0; a<NUMDIMS; a++) {
        const double R_aa = cbe_basis_T_r(moments, a, a) * inv_rho;
        cbe_basis_T_w(fluxes, a, a,
            R_aa * fluxes[0] + pstress_coef * A_norm * 2.0 * v[a] * S_n[a]
            + gomega_coef * A_norm * S_n[a] * S_n[a]);
        for(int b=a+1; b<NUMDIMS; b++) {
            const double R_ab = cbe_basis_T_r(moments, a, b) * inv_rho;
            cbe_basis_T_w(fluxes, a, b,
                R_ab * fluxes[0] + pstress_coef * A_norm * (v[a]*S_n[b] + S_n[a]*v[b])
                + gomega_coef * A_norm * S_n[a] * S_n[b]);
        }
    }
#endif

#if defined(CBE_INTEGRATOR_HEATFLUX)
    {
        double jq[5];
        cbe_shape_onesided_central_moments(rho, u_out, c_x, shp, jq);
        double M0 = u_out*jq[0] + jq[1];
        double M1 = u_out*jq[1] + jq[2];
        double M2 = u_out*jq[2] + jq[3];
        double M3 = u_out*jq[3] + jq[4];
        const double sigma_n2=c_x*c_x/3.0;
        double e[3]={0,0,0},C[3][3]={{0,0,0},{0,0,0},{0,0,0}};
        double R[3][3];cbe_basis_T_load_active_scaled(moments,inv_rho,R);
        for(int k=0;k<NUMDIMS;k++)if(sigma_n2>MIN_REAL_NUMBER)e[k]=S_n[k]/sigma_n2;
        for(int k=0;k<NUMDIMS;k++)for(int l=0;l<NUMDIMS;l++)C[k][l]=R[k][l]-v[k]*v[l]-sigma_n2*e[k]*e[l];
        if(!(sigma_n2>MIN_REAL_NUMBER)){M1=M2=M3=0.0;for(int k=0;k<3;k++)e[k]=0.0;}
        double trC=0.0,u2=0.0,ue=0.0,e2=0.0;
        for(int k=0;k<NUMDIMS;k++){trC+=C[k][k];u2+=v[k]*v[k];ue+=v[k]*e[k];e2+=e[k]*e[k];}
        double G[3][3]={{0,0,0},{0,0,0},{0,0,0}}, trG=0.0, q_rem[3]={0,0,0};
        if(NUMDIMS>1 && sigma_n2>MIN_REAL_NUMBER && rho>=meff_floor) {
            double S_loc[3][3]={{0,0,0},{0,0,0},{0,0,0}}, trS_loc=0.0;
            for(int a=0;a<NUMDIMS;a++)for(int b=0;b<NUMDIMS;b++){S_loc[a][b]=R[a][b]-v[a]*v[b]; if(a==b) trS_loc+=S_loc[a][b];}
            double prim_loc[CBE_INTEGRATOR_NMOMENTS], qtilde_loc[3]={0,0,0}, lam[3]={0,0,0}, sw=0.0;
            cbe_moments_to_primitives_row(moments, prim_loc);
            for(int k=0;k<NUMDIMS;k++) qtilde_loc[k]=cbe_basis_q_r(prim_loc,k);
            cbe_heatflux_lambda_and_skew(S_loc, qtilde_loc, lam, &sw);
            const double smax = CBE_SHAT_MAX * (1.0 - 1.0e-9);
            if(sw > smax && sw > MIN_REAL_NUMBER) {
                const double sc = smax / sw;
                for(int k=0;k<NUMDIMS;k++) lam[k] *= sc;
            }
            double lam_n=0.0; for(int k=0;k<NUMDIMS;k++) lam_n+=lam[k]*n_hat[k];
            const double inv_sn2=1.0/sigma_n2;
            for(int a=0;a<NUMDIMS;a++)for(int b=a;b<NUMDIMS;b++) {
                const double gab=lam_n*S_loc[a][b]+lam[a]*S_n[b]+lam[b]*S_n[a]-3.0*lam_n*sigma_n2*e[a]*e[b];
                G[a][b]=gab; G[b][a]=gab;
                cbe_basis_T_w(fluxes,a,b,cbe_basis_T_r(fluxes,a,b)+A_norm*(M1*inv_sn2)*gab);
            }
            for(int a=0;a<NUMDIMS;a++) trG+=G[a][a];
            for(int k=0;k<NUMDIMS;k++) {
                double Slam_k=0.0, Ge_k=0.0;
                for(int l=0;l<NUMDIMS;l++){Slam_k+=S_loc[k][l]*lam[l]; Ge_k+=G[k][l]*e[l];}
                const double qt_reg_k = trS_loc*lam[k] + 2.0*Slam_k;
                q_rem[k] = qt_reg_k - (3.0*lam_n*sigma_n2*e2)*e[k] - (2.0*Ge_k + e[k]*trG);
            }
        }
        const double inv_sn2_q=(sigma_n2>MIN_REAL_NUMBER)?(1.0/sigma_n2):0.0;
        for(int k=0;k<NUMDIMS;k++){double Cu=0.0,Ce=0.0,Gu=0.0,Ge=0.0;
            for(int l=0;l<NUMDIMS;l++){Cu+=C[k][l]*v[l];Ce+=C[k][l]*e[l];Gu+=G[k][l]*v[l];Ge+=G[k][l]*e[l];}
            const double fq=M0*(v[k]*(u2+trC)+2.0*Cu+q_rem[k])
                +M1*(e[k]*(u2+trC)+2.0*v[k]*ue+2.0*Ce)
                +M2*(2.0*e[k]*ue+v[k]*e2)+M3*e[k]*e2
                +(M1*inv_sn2_q)*(2.0*Gu+v[k]*trG)+(M2*inv_sn2_q)*(2.0*Ge+e[k]*trG);
            cbe_basis_q_w(fluxes,k,A_norm*fq);}
    }
#else
    (void)meff_floor;
#endif

    return (fabs(u_out) + support_hw) * A_norm;
}


/* Conservative cell-state realizability repair.
 *
 * Single SSOT operator inside do_cbe_drift_kick_kernel. Operates on
 * RELATIVE-FRAME storage (the canonical pi.CBE_basis_moments layout after
 * the absolute round-trip).
 *
 * Conservation contract (preserved to roundoff except where explicitly
 * lossy-with-bounded-magnitude):
 *   Sum_b m_b               preserved via donation arithmetic
 *   Sum_b p_rel_b[a]        preserved (active a)
 *   Sum_b T_rel_b[a,b]      preserved (active a <= b, FULL active tensor)
 *   each row leaves realizable: m_b > 0 AND central S PSD in active dims
 *   no stochastic perturbations
 *   no global abort
 *
 * Residual sign convention (used throughout Step 5+):
 *   residual = target_cell_sum_BEFORE_repair - cell_sum_AFTER_local_repairs
 *   donor   += residual_share   =>   cell_sum_after == target_cell_sum
 *
 * Step outline:
 *   0  guard NaN/Inf, M0 <= 0 -> no-op return (upstream NaN bug class).
 *   1  snapshot target cell invariants (M0, P0, T0); V_bulk = P0/M0.
 *   2  identify empty bases (m_b < m_thresh).
 *   3  reset empties to comoving-inert in RELATIVE storage:
 *        m = m_thresh; p_rel = 0; T_rel = 0.
 *      (do NOT write m*V_bulk into stored slots; storage is
 *      relative-frame. An inert basis comoving with the cell bulk has
 *      p_rel = 0 and T_rel = 0 by definition.)
 *      Special case: if ALL bases are empty, skip reset entirely
 *      (would over-mass by NBASIS * m_thresh - M0).
 *   4  row-local PSD projection on non-empty bases. NOT cell-conservative;
 *      trace-deltas flow into Step 5 residual.
 *   5  compute residual vs Step 1 target; precompute cell scales.
 *   6  donate residual:
 *        (a) single-donor most-massive realizable; if donor stays
 *            realizable -> done.
 *        (b) multi-donor weighted by m_b at f=1; if all realizable -> done.
 *        (c) continuous bisection on f in [0,1] for the largest realizable
 *            multi-donor fraction; apply at f_lo; unabsorbed = (1-f_lo)*res.
 *   7  bounded acceptance + deterministic mass-positive proportional fallback:
 *        if |unabsorbed| <= EPS_CONS * cell_scale -> accept FP-scale loss
 *        else distribute the FULL unabsorbed residual proportionally over
 *          all bases by current mass fraction (w_b = m_b / M_cur, where
 *          M_cur = Sum m_b at Step 7 entry = M_new + f_eff*res_M). Adds
 *          exactly unab_M to the cell sum -> Sum m_b restored to M0
 *          (similarly for p_rel and T_rel). Mass positivity guaranteed
 *          since m_b_new = m_b * M0 / M_cur > 0 whenever M0 > 0 (Step 0
 *          guard) and M_cur > 0 (all m_b > 0 after Step 6).
 *   8  defensive final realizability sweep. Any non-realizable row after
 *      Step 7 gets row-local PSD projection (preserves m_b and p_b; touches
 *      stress only). Trace-delta bounded by NBASIS * CBE_SPD_RELATIVE_FLOOR *
 *      max_trace_central_S; FP-scale on smooth inputs (empirical).
 *
 * dT_out (nullable): accumulates Sum trace-delta from all PSD projections
 * (Step 4 + Step 8). Same contract as the prior legacy chain so downstream
 * cbe_diagnostics col-8 semantics carry through. */
KOKKOS_INLINE_FUNCTION
static void cbe_repair_basis_states_core(
    double (&moments)[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS],
    double *dT_out)
{
    double dT_local = 0.0;

    /* ----- Step 0: input guard. ----- */
    {
        bool any_nonfinite = false;
        double M0_probe = 0.0;
        for(int j = 0; j < CBE_INTEGRATOR_NBASIS; j++) {
            int ncheck=CBE_INTEGRATOR_NMOMENTS;
#if defined(CBE_INTEGRATOR_HEATFLUX)
            ncheck-=NUMDIMS;
#endif
            for(int k = 0; k < ncheck; k++) {
                if(!isfinite(moments[j][k])) { any_nonfinite = true; break; }
            }
            if(any_nonfinite) break;
            M0_probe += moments[j][0];
        }
        if(any_nonfinite || !(M0_probe > 0)) {
            if(dT_out) *dT_out = 0.0;
            return;
        }
#if defined(CBE_INTEGRATOR_HEATFLUX)
        /* A bad Q is not allowed to bypass the lower-moment repair.  Replace
         * only that row's Q by its zero-qtilde raw value. */
        for(int j=0;j<CBE_INTEGRATOR_NBASIS;j++) {
            bool badq=false;for(int k=0;k<NUMDIMS;k++)badq=badq||!isfinite(cbe_basis_q_r(moments[j],k));
            if(!badq||!(moments[j][0]>MIN_REAL_NUMBER))continue;
            const double m=moments[j][0],im=1.0/m;double v[3];cbe_basis_v_load_3(moments[j],v);
            double R[3][3],S[3][3],trS=0.0,v2=0.0;cbe_basis_T_load_active_scaled(moments[j],im,R);
            for(int a=0;a<NUMDIMS;a++){v2+=v[a]*v[a];for(int b=0;b<NUMDIMS;b++)S[a][b]=R[a][b]-v[a]*v[b];trS+=S[a][a];}
            for(int k=0;k<NUMDIMS;k++){double Sv=0.0;for(int l=0;l<NUMDIMS;l++)Sv+=S[k][l]*v[l];cbe_basis_q_w(moments[j],k,m*(2.0*Sv+v[k]*(trS+v2)));}
        }
#endif
    }

    /* ----- Step 1: snapshot target cell invariants. ----- */
    double M0 = 0.0;
    double P0[3] = {0.0, 0.0, 0.0};
    for(int j = 0; j < CBE_INTEGRATOR_NBASIS; j++) {
        M0 += moments[j][0];
        for(int a = 0; a < NUMDIMS; a++) P0[a] += cbe_basis_p_r(moments[j], a);
    }
    const double V_bulk[3] = { P0[0] / M0, P0[1] / M0, P0[2] / M0 };
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
    double T0[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    for(int j = 0; j < CBE_INTEGRATOR_NBASIS; j++) {
        for(int a = 0; a < NUMDIMS; a++) {
            for(int b = a; b < NUMDIMS; b++) {
                T0[a][b] += cbe_basis_T_r(moments[j], a, b);
            }
        }
    }
#endif

    /* ----- Step 2: identify empties. ----- */
    const double m_thresh = DMAX(CBE_REPAIR_EPS_M_ABS,
                                  CBE_REPAIR_EPS_M_REL * M0 / (double)CBE_INTEGRATOR_NBASIS);
    bool is_empty[CBE_INTEGRATOR_NBASIS];
    int empty_count = 0;
    for(int j = 0; j < CBE_INTEGRATOR_NBASIS; j++) {
        is_empty[j] = (moments[j][0] < m_thresh);
        if(is_empty[j]) empty_count++;
    }

    /* ----- Step 3: reset empties to comoving-inert RELATIVE storage.
     * Inert basis comoving with V_bulk in absolute frame -> relative
     * storage: m = m_thresh, p_rel = 0, T_rel = 0. The cell-sum changes
     * caused by these assignments flow into Step 5 residual. Special-case:
     * if every basis is empty, skip reset (NBASIS*m_thresh > M0
     * over-masses the cell). ----- */
    if(empty_count > 0 && empty_count < CBE_INTEGRATOR_NBASIS) {
        for(int j = 0; j < CBE_INTEGRATOR_NBASIS; j++) {
            if(!is_empty[j]) continue;
            moments[j][0] = m_thresh;
            for(int a = 0; a < NUMDIMS; a++) cbe_basis_p_w(moments[j], a, 0.0);
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
            for(int a = 0; a < NUMDIMS; a++) {
                for(int b = a; b < NUMDIMS; b++) {
                    cbe_basis_T_w(moments[j], a, b, 0.0);
                }
            }
#endif
#if defined(CBE_INTEGRATOR_HEATFLUX)
            for(int a=0;a<NUMDIMS;a++)cbe_basis_q_w(moments[j],a,0.0);
#endif
        }
    }

    /* ----- Step 4: row-local PSD projection on the (non-empty) goods.
     * Projection is NOT cell-conservative; the trace-deltas it introduces
     * flow into the Step 5 residual which the donor mechanism absorbs. */
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
    for(int j = 0; j < CBE_INTEGRATOR_NBASIS; j++) {
        if(is_empty[j]) continue;
        const double m_b = moments[j][0];
        if(!(m_b > 0)) continue;
        double v[3]; cbe_basis_v_load_3(moments[j], v);
        double v_dot_v = 0.0;
        for(int a = 0; a < NUMDIMS; a++) v_dot_v += v[a] * v[a];
        const double trace_R_active  = cbe_basis_T_trace_active(
            moments[j], 1.0 / m_b);
        const double trace_S_central = trace_R_active - v_dot_v;
        const double trace_S_pos     = DMAX(trace_S_central, MIN_REAL_NUMBER);
        const double eigenvalue_floor = CBE_SPD_RELATIVE_FLOOR * trace_S_pos;
        double dT_basis = 0.0;
        (void)cbe_basis_row_project_central_stress_to_PSD(
            moments[j], eigenvalue_floor, &dT_basis);
        dT_local += dT_basis;
    }
#endif

    /* ----- Step 5: residual = target - current_after_local_repairs.
     * Donor application later: donor += residual_share -> cell_sum
     * returns to target. ----- */
    double M_new = 0.0;
    double P_new[3] = {0.0, 0.0, 0.0};
    for(int j = 0; j < CBE_INTEGRATOR_NBASIS; j++) {
        M_new += moments[j][0];
        for(int a = 0; a < NUMDIMS; a++) P_new[a] += cbe_basis_p_r(moments[j], a);
    }
    double res_M    = M0 - M_new;
    double res_P[3] = { P0[0] - P_new[0], P0[1] - P_new[1], P0[2] - P_new[2] };
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
    double T_new[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    for(int j = 0; j < CBE_INTEGRATOR_NBASIS; j++) {
        for(int a = 0; a < NUMDIMS; a++) {
            for(int b = a; b < NUMDIMS; b++) {
                T_new[a][b] += cbe_basis_T_r(moments[j], a, b);
            }
        }
    }
    double res_T[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    for(int a = 0; a < NUMDIMS; a++) {
        for(int b = a; b < NUMDIMS; b++) {
            res_T[a][b] = T0[a][b] - T_new[a][b];
        }
    }
#endif

    /* Cell scales for FP-bounded acceptance test in Step 7. */
    double V_bulk_norm = 0.0;
    for(int a = 0; a < NUMDIMS; a++) V_bulk_norm += V_bulk[a] * V_bulk[a];
    V_bulk_norm = sqrt(V_bulk_norm);
    double max_abs_P0 = 0.0;
    for(int a = 0; a < NUMDIMS; a++) {
        const double ap = fabs(P0[a]); if(ap > max_abs_P0) max_abs_P0 = ap;
    }
    const double cell_scale_M = M0;
    const double cell_scale_P = DMAX(M0 * V_bulk_norm, max_abs_P0);
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
    double max_abs_T0 = 0.0;
    for(int a = 0; a < NUMDIMS; a++) {
        for(int b = a; b < NUMDIMS; b++) {
            const double at = fabs(T0[a][b]); if(at > max_abs_T0) max_abs_T0 = at;
        }
    }
    const double cell_scale_T = DMAX(M0 * V_bulk_norm * V_bulk_norm, max_abs_T0);
#endif

    /* ----- Step 6: donate residual.
     * (a) single-donor most-massive realizable
     * (b) multi-donor weighted by m_b at f=1
     * (c) continuous bisection on f in [0,1] ----- */
    bool   is_candidate[CBE_INTEGRATOR_NBASIS];
    double cand_m[CBE_INTEGRATOR_NBASIS];
    double cand_m_sum = 0.0;
    int    sd_idx = -1; double sd_m = -1.0;
    for(int j = 0; j < CBE_INTEGRATOR_NBASIS; j++) {
        is_candidate[j] = cbe_basis_row_is_realizable(
            moments[j], CBE_REPAIR_EPS_M_REL);
        cand_m[j]   = is_candidate[j] ? moments[j][0] : 0.0;
        cand_m_sum += cand_m[j];
        if(is_candidate[j] && moments[j][0] > sd_m) {
            sd_m = moments[j][0]; sd_idx = j;
        }
    }

    /* saved[]: per-row pre-donation state for revert / bisection restore. */
    double saved[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS];
    for(int j = 0; j < CBE_INTEGRATOR_NBASIS; j++) {
        for(int k = 0; k < CBE_INTEGRATOR_NMOMENTS; k++) saved[j][k] = moments[j][k];
    }

    bool single_ok = false;
    if(sd_idx >= 0 && cand_m_sum > 0) {
        moments[sd_idx][0] += res_M;
        for(int a = 0; a < NUMDIMS; a++)
            cbe_basis_p_a(moments[sd_idx], a, res_P[a]);
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
        for(int a = 0; a < NUMDIMS; a++) {
            for(int b = a; b < NUMDIMS; b++) {
                cbe_basis_T_w(moments[sd_idx], a, b,
                    cbe_basis_T_r(moments[sd_idx], a, b) + res_T[a][b]);
            }
        }
#endif
        single_ok = cbe_basis_row_is_realizable(
            moments[sd_idx], CBE_REPAIR_EPS_M_REL);
        if(!single_ok) {
            for(int k = 0; k < CBE_INTEGRATOR_NMOMENTS; k++)
                moments[sd_idx][k] = saved[sd_idx][k];
        }
    }

    double f_eff = single_ok ? 1.0 : 0.0;

    if(!single_ok && cand_m_sum > 0) {
        /* Bisection bracket: f_lo always realizable (start at 0),
         * f_hi might not be. Initial probe at f=1. */
        double f_lo = 0.0, f_hi = 1.0;

        /* apply_at_f(f): restore all candidate rows from saved[], then add
         * (cand_m[j] / cand_m_sum) * f * residual to each candidate. */
        for(int probe = 0; probe < 2 + 40; probe++) {
            double f_try;
            if(probe == 0)      f_try = 1.0;
            else if(probe == 1) { /* if f=1 worked, stop */
                if(f_lo > 0.0) break;
                f_try = 0.5;
            } else {
                f_try = 0.5 * (f_lo + f_hi);
                if((f_hi - f_lo) < 1e-14) break;
            }
            /* Restore candidates. */
            for(int j = 0; j < CBE_INTEGRATOR_NBASIS; j++) {
                if(!is_candidate[j]) continue;
                for(int k = 0; k < CBE_INTEGRATOR_NMOMENTS; k++)
                    moments[j][k] = saved[j][k];
            }
            /* Apply weighted share at f_try. */
            for(int j = 0; j < CBE_INTEGRATOR_NBASIS; j++) {
                if(!is_candidate[j]) continue;
                const double w = cand_m[j] / cand_m_sum;
                moments[j][0] += w * f_try * res_M;
                for(int a = 0; a < NUMDIMS; a++)
                    cbe_basis_p_a(moments[j], a, w * f_try * res_P[a]);
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
                for(int a = 0; a < NUMDIMS; a++) {
                    for(int b = a; b < NUMDIMS; b++) {
                        cbe_basis_T_w(moments[j], a, b,
                            cbe_basis_T_r(moments[j], a, b) + w * f_try * res_T[a][b]);
                    }
                }
#endif
            }
            /* Check realizability of all candidates. */
            bool all_ok = true;
            for(int j = 0; j < CBE_INTEGRATOR_NBASIS; j++) {
                if(!is_candidate[j]) continue;
                if(!cbe_basis_row_is_realizable(moments[j], CBE_REPAIR_EPS_M_REL)) {
                    all_ok = false; break;
                }
            }
            if(all_ok) {
                f_lo = f_try;
                if(f_try >= 1.0 - 1e-15) break;
            } else {
                f_hi = f_try;
            }
        }
        /* Final: ensure state reflects f_lo (the largest realizable f). */
        for(int j = 0; j < CBE_INTEGRATOR_NBASIS; j++) {
            if(!is_candidate[j]) continue;
            for(int k = 0; k < CBE_INTEGRATOR_NMOMENTS; k++)
                moments[j][k] = saved[j][k];
            const double w = cand_m[j] / cand_m_sum;
            moments[j][0] += w * f_lo * res_M;
            for(int a = 0; a < NUMDIMS; a++)
                cbe_basis_p_a(moments[j], a, w * f_lo * res_P[a]);
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
            for(int a = 0; a < NUMDIMS; a++) {
                for(int b = a; b < NUMDIMS; b++) {
                    cbe_basis_T_w(moments[j], a, b,
                        cbe_basis_T_r(moments[j], a, b) + w * f_lo * res_T[a][b]);
                }
            }
#endif
        }
        f_eff = f_lo;
    }

    /* ----- Step 7: bounded acceptance + deterministic conservative fallback. */
    if(f_eff < 1.0 - 1e-15) {
        const double unabs_f = 1.0 - f_eff;
        const double unab_M    = unabs_f * res_M;
        const double unab_P[3] = { unabs_f*res_P[0], unabs_f*res_P[1], unabs_f*res_P[2] };
        double abs_unab_P = 0.0;
        for(int a = 0; a < NUMDIMS; a++) abs_unab_P += fabs(unab_P[a]);
        double abs_unab_T = 0.0;
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
        double unab_T[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
        for(int a = 0; a < NUMDIMS; a++) {
            for(int b = a; b < NUMDIMS; b++) {
                unab_T[a][b] = unabs_f * res_T[a][b];
                abs_unab_T  += fabs(unab_T[a][b]);
            }
        }
#endif
        const bool M_fp = (fabs(unab_M) <= CBE_REPAIR_EPS_CONS * cell_scale_M);
        const bool P_fp = (abs_unab_P  <= CBE_REPAIR_EPS_CONS * cell_scale_P);
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
        const bool T_fp = (abs_unab_T  <= CBE_REPAIR_EPS_CONS * cell_scale_T);
#else
        const bool T_fp = true;
#endif
        if(!(M_fp && P_fp && T_fp)) {
            /* Deterministic mass-positive proportional fallback. Avoids
             * concentrating the FULL unabsorbed residual on a single donor,
             * which (a) could leave m_donor <= 0 for large negative unab_M,
             * and (b) would rely on a row-local PSD projection of unbounded
             * magnitude to clean up T.
             *
             * The denominator must be the CURRENT cell mass sum (post-Step-6
             * donation at f_eff), NOT
             * M_new (the pre-donation sum). At Step 7 entry the cell holds
             *   M_cur = M_new + f_eff * res_M
             * so applying (m_b / M_cur) * unab_M gives Sum w_j = 1 exactly
             * and the proportional distribution adds exactly unab_M to the
             * cell sum -> M_after = M_cur + unab_M = M_new + res_M = M0,
             * the target. Using M_new (the pre-donation sum) instead would
             * scale the donation by M_cur/M_new and break conservation when
             * f_eff > 0.
             *
             * Proportional distribution per-row:
             *   m_b   += (m_b / M_cur) * unab_M
             *   p_b   += (m_b / M_cur) * unab_P
             *   T_b   += (m_b / M_cur) * unab_T
             * preserves Sum m_b, Sum p_b, Sum T_b EXACTLY. Mass positivity:
             *   m_b_new = m_b * (M_cur + unab_M) / M_cur = m_b * M0 / M_cur
             * is positive whenever M0 > 0 (Step 0 guard) AND M_cur > 0
             * (Step 6 produces all candidate m_b > 0 by realizability, and
             * Step 3 reset gives empties m_b = m_thresh > 0). Per-row
             * realizability after proportional shift is NOT guaranteed -- the
             * defensive Step 8 sweep below row-locally projects to PSD if
             * needed. Step 8 projection touches only stress slots (preserves
             * m_b and p_b row-locally); trace-delta is bounded by
             *   NBASIS * CBE_SPD_RELATIVE_FLOOR * max_row_trace_central_S
             * and is FP-scale on smooth inputs (verified empirically by the
             * cold/warm Mac smoke; a non-FP magnitude signals upstream
             * pathological cell state surfaced via the dT_out path). */
            double M_cur = 0.0;
            for(int j = 0; j < CBE_INTEGRATOR_NBASIS; j++) M_cur += moments[j][0];
            if(M_cur > 0) {
                for(int j = 0; j < CBE_INTEGRATOR_NBASIS; j++) {
                    const double w_j = moments[j][0] / M_cur;
                    moments[j][0] += w_j * unab_M;
                    for(int a = 0; a < NUMDIMS; a++)
                        cbe_basis_p_a(moments[j], a, w_j * unab_P[a]);
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
                    for(int a = 0; a < NUMDIMS; a++) {
                        for(int b = a; b < NUMDIMS; b++) {
                            cbe_basis_T_w(moments[j], a, b,
                                cbe_basis_T_r(moments[j], a, b) + w_j * unab_T[a][b]);
                        }
                    }
#endif
                }
            }
            (void)abs_unab_P; (void)abs_unab_T;   /* used only in fp-test above */
        }
    }

    /* ----- Step 8: defensive final realizability sweep. Should not fire
     * post Step 7 (donor was already projected). Row-local PSD projection
     * preserves m_b individually; trace-delta accumulated into dT_local. */
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
    for(int j = 0; j < CBE_INTEGRATOR_NBASIS; j++) {
        if(cbe_basis_row_is_realizable(moments[j], CBE_REPAIR_EPS_M_REL))
            continue;
        const double m_b = moments[j][0];
        if(!(m_b > 0)) continue;
        double dT_last = 0.0;
        (void)cbe_basis_row_project_central_stress_to_PSD(
            moments[j], 0.0, &dT_last);
        dT_local += dT_last;
    }
#endif

    if(dT_out) *dT_out = dT_local;
}

/* Thin particle-object wrapper preserving the original conserved-path call
 * signature: forwards the particle's conserved basis moments to the
 * array-level core above. The predictor (later) calls the core directly on
 * the predicted (_pred) storage so conserved state is never touched. */
#ifdef CBE_INTEGRATOR_OWN_MESH
KOKKOS_INLINE_FUNCTION
static void cbe_repair_cell_conservative_basis_states(
    struct particle_data& pi,
    double *dT_out)
{
    cbe_repair_basis_states_core(pi.CBE_basis_moments, dT_out);
}
#endif


/* Per-step q-clamp telemetry (accumulated over a cell's bases, then per rank).
 * Defined unconditionally so the drift-kick signature need not be #ifdef-built;
 * only populated under HEATFLUX. n_clamped counts ONLY genuine skew-bound
 * rescales (the load-bearing metric); n_frozen counts the routine low-mass-wing
 * freezes separately so they do not dominate the pass/fail signal. */
struct CbeQClampStats { long long n_clamped; long long n_frozen; double mass_clamped; double max_shat; double dQ_abs; };

#if defined(CBE_INTEGRATOR_HEATFLUX)
/* Heat-flux realizability clamp on the CELL state (relative-frame storage),
 * run right after the conservative m/p/T repair so it operates on a realizable
 * (rho, p, S). The evolved heat flux has no realizability guarantee of its own:
 * a compressing flow (sigma falling) drives the dimensionless skew shat =
 * |q~|/sigma_eff^3 outside the shape family's representable bound, which the
 * flux can only paper over by clamping its OWN shape while the stored state
 * drifts off the closure manifold. This restores the stored state to the
 * manifold, holding (m, p, T) EXACTLY (only the Q slots are rewritten, via the
 * inverse q~->Q map), so mass/momentum/second-moment conservation is untouched;
 * Q is not invariant under the clamp, so every change is ledgered.
 *
 * The global bound is the exact anisotropic worst-direction value
 * 3 sqrt(lambda^T S^-1 lambda), with (trS I+2S)lambda=qtilde; it reduces to
 * qtilde/sigma^3 in 1D. m_eff low-mass
 * floor FIRST: bases below meff_floor_frac * m_cell are frozen to symmetric
 * (q~ = 0) -- their q is noise and must not dominate telemetry or repair. Above
 * the floor, q~ is rescaled into shat_bound = CBE_SHAT_MAX*(1-margin). */
KOKKOS_INLINE_FUNCTION
void cbe_clamp_cell_heatflux_realizable(
    double (&moments)[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS],
    double meff_floor_frac,
    CbeQClampStats *stats,
    double dt_over_h_scale=0.0)
{
    double m_cell = 0.0;
    for(int b = 0; b < CBE_INTEGRATOR_NBASIS; b++)
        if(moments[b][0] > 0) m_cell += moments[b][0];
    const double m_floor = meff_floor_frac * m_cell;
    const double shat_bound = CBE_SHAT_MAX * (1.0 - 1.0e-6);
    double cell_trS=0.0;
    for(int b=0;b<CBE_INTEGRATOR_NBASIS;b++)if(moments[b][0]>MIN_REAL_NUMBER){double pr[CBE_INTEGRATOR_NMOMENTS];cbe_moments_to_primitives_row(moments[b],pr);cell_trS+=moments[b][0]*cbe_basis_T_trace_active(pr,1.0);}
    cell_trS=(m_cell>MIN_REAL_NUMBER)?cell_trS/m_cell:0.0;

    for(int b = 0; b < CBE_INTEGRATOR_NBASIS; b++) {
        const double m = moments[b][0];
        if(!(m > MIN_REAL_NUMBER)) continue;
        double prim[CBE_INTEGRATOR_NMOMENTS];
        cbe_moments_to_primitives_row(moments[b], prim);       /* rho, v, S, q~ */
        double v[3] = {0,0,0}, q_tilde[3] = {0,0,0};
        for(int k = 0; k < NUMDIMS; k++) { v[k] = cbe_basis_p_r(prim, k); q_tilde[k] = cbe_basis_q_r(prim, k); }
        double S[3][3]; cbe_basis_T_load_active(prim, S);
        double trS = 0.0, v2 = 0.0;
        for(int a = 0; a < NUMDIMS; a++) { trS += S[a][a]; v2 += v[a]*v[a]; }
        double scale = 1.0;
        bool is_freeze = false;
        const double cold_ref=1.0e-6*DMAX(cell_trS/(double)NUMDIMS,MIN_REAL_NUMBER);
        if(m<m_floor || trS/(double)NUMDIMS<=cold_ref){scale=0.0;is_freeze=true;}
        double lambda[3],shat=0.0;
        if(!is_freeze)cbe_heatflux_lambda_and_skew(S,q_tilde,lambda,&shat);
        if(stats&&!is_freeze&&shat>stats->max_shat)stats->max_shat=shat;
        if(!is_freeze&&shat>0.5*shat_bound&&dt_over_h_scale>0.0){
            const double x=(shat/shat_bound-0.5)/0.5;
            scale=exp(-2.0*x*x*sqrt(DMAX(trS/(double)NUMDIMS,0.0))*dt_over_h_scale);
            shat*=scale;
        }
        if(!is_freeze&&shat>shat_bound)scale*=shat_bound/shat;
        if(scale >= 1.0) continue;                                      /* in range: nothing to do */

        /* Rewrite ONLY the Q slots (m/p/T untouched -> exact) via the inverse
         * q~ -> Q map: Q_k = m ( q~_k + 2 S_kj v_j + v_k (trS + |v|^2) ). */
        double dQ = 0.0;
        for(int k = 0; k < NUMDIMS; k++) {
            double Sv = 0.0;
            for(int j = 0; j < NUMDIMS; j++) Sv += S[k][j] * v[j];
            const double Qnew = m * (scale * q_tilde[k] + 2.0 * Sv + v[k] * (trS + v2));
            dQ += fabs(Qnew - moments[b][cbe_q_idx(k)]);
            cbe_basis_q_w(moments[b], k, Qnew);
        }
        if(stats) {
            if(is_freeze) stats->n_frozen  += 1;
            else        { stats->n_clamped += 1; stats->mass_clamped += m; stats->dQ_abs += dQ; }
        }
    }
}
#endif /* CBE_INTEGRATOR_HEATFLUX */

#ifdef CBE_INTEGRATOR_ON_GAS_MESH
KOKKOS_INLINE_FUNCTION
void cbe_repair_absolute_basis_states(
    double (&moments)[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS],
    double meff_floor_frac, double dt_over_h=0.0)
{
    double m_cbe = 0, p_cbe[3] = {0, 0, 0};
    for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++) {
        m_cbe += moments[kb][0];
        for(int kd = 0; kd < NUMDIMS; kd++)
            p_cbe[kd] += cbe_basis_p_r(moments[kb], kd);
    }

    double V_bulk[3] = {0, 0, 0};
    if(m_cbe > 0 && isfinite(m_cbe))
        for(int kd = 0; kd < NUMDIMS; kd++)
            if(isfinite(p_cbe[kd])) V_bulk[kd] = p_cbe[kd] / m_cbe;

    const double origin[3] = {0, 0, 0};
    for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++) {
        double m, p[3], T[3][3], Q[3];
        cbe_relative_row_to_absolute(moments[kb], origin, &m, p, T, Q);
        cbe_absolute_to_relative_row(m, p, T, Q, V_bulk, moments[kb]);
    }

    cbe_repair_basis_states_core(moments, (double *)0);
#ifdef CBE_INTEGRATOR_HEATFLUX
    cbe_clamp_cell_heatflux_realizable(moments, meff_floor_frac,
                                        (CbeQClampStats *)0, dt_over_h);
#else
    (void)meff_floor_frac; (void)dt_over_h;
#endif

    for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++) {
        double m, p[3], T[3][3], Q[3];
        cbe_relative_row_to_absolute(moments[kb], V_bulk, &m, p, T, Q);
        cbe_absolute_to_relative_row(m, p, T, Q, origin, moments[kb]);
    }
}

KOKKOS_INLINE_FUNCTION
void cbe_zero_gas_cell_moments(struct gas_cell_data &cell)
{
    for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++)
        for(int km = 0; km < CBE_INTEGRATOR_NMOMENTS; km++) {
            cell.CBE_basis_moments[kb][km] = 0;
            cell.CBE_basis_moments_pred[kb][km] = 0;
        }
}

KOKKOS_INLINE_FUNCTION
void cbe_zero_gas_cell_state(struct gas_cell_data &cell)
{
    cell.CBE_MaxSignalVel = 0;
#ifdef CBE_INTEGRATOR_DUST
    cell.CBE_GrainNumber = cell.CBE_GrainNumber_dt = 0;
#ifdef GRAIN_EVOLUTION
    for(int s=0;s<GRAIN_NUM_SPECIES;s++) cell.CBE_DustSpeciesMass[s]=cell.CBE_DustSpeciesMass_dt[s]=0;
#endif
#endif
    cbe_zero_gas_cell_moments(cell);
    for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++) {
        cell.CBE_basis_out_mass_dt[kb] = 0;
        for(int km = 0; km < CBE_INTEGRATOR_NMOMENTS; km++) {
            cell.CBE_basis_moments_dt[kb][km] = 0;
#ifdef CBE_INTEGRATOR_WITHGRADIENTS
            for(int kd = 0; kd < 3; kd++)
                cell.Gradients_CBE_basis_moments[kb][km][kd] = 0;
#endif
        }
#ifdef CBE_INTEGRATOR_WITHGRADIENTS
        for(int kd = 0; kd < 3; kd++) cell.Gradients_CBE_prev_rho[kb][kd] = 0;
#endif
    }
#if defined(CBE_INTEGRATOR_RADIATION) && defined(CBE_INTEGRATOR_ON_GAS_MESH)
    for(int kf=0;kf<N_RT_FREQ_BINS;kf++)
        for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++)
            for(int km=0;km<9;km++) {
                cell.CBE_Rad_moments[kf][kb][km]=0;
                cell.CBE_Rad_moments_pred[kf][kb][km]=0;
                cell.CBE_Rad_moments_dt[kf][kb][km]=0;
#ifdef CBE_INTEGRATOR_WITHGRADIENTS
                for(int kd=0;kd<3;kd++) cell.CBE_Rad_gradients[kf][kb][km][kd]=0;
#endif
            }
#ifdef RT_INFRARED
    for(int kb=0;kb<CBE_INTEGRATOR_NBASIS;kb++) {
        cell.CBE_Rad_IR_S[kb]=0;
        cell.CBE_Rad_IR_S_pred[kb]=0;
        cell.CBE_Rad_IR_S_dt[kb]=0;
#ifdef CBE_INTEGRATOR_WITHGRADIENTS
        for(int kd=0;kd<3;kd++) cell.CBE_Rad_IR_S_gradients[kb][kd]=0;
#endif
    }
#endif
#endif
}

KOKKOS_INLINE_FUNCTION
void do_cbe_drift_kick_gas_kernel(struct gas_cell_data &cell, double dt,
                                  double meff_floor_frac, MyFloat *grain_size=0,
                                  double grain_size_min=0, MyFloat *grain_composition=0,
                                  double dt_over_h=0.0)
{
    double m_cbe = 0;
    for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++) {
        for(int km = 0; km < CBE_INTEGRATOR_NMOMENTS; km++)
            cell.CBE_basis_moments[kb][km] += dt * cell.CBE_basis_moments_dt[kb][km];
        m_cbe += cell.CBE_basis_moments[kb][0];
    }
    if(!(m_cbe > 0) || !isfinite(m_cbe)) {
#ifdef CBE_INTEGRATOR_DUST
        if(grain_size) {
            cell.CBE_GrainNumber=0;
#ifdef GRAIN_EVOLUTION
            for(int s=0;s<GRAIN_NUM_SPECIES;s++) cell.CBE_DustSpeciesMass[s]=0;
#endif
        }
#endif
        cbe_zero_gas_cell_moments(cell);
        return;
    }
    cbe_repair_absolute_basis_states(cell.CBE_basis_moments, meff_floor_frac, dt_over_h);
#ifdef CBE_INTEGRATOR_DUST
    if(grain_size) {
        cell.CBE_GrainNumber += dt*cell.CBE_GrainNumber_dt;
#ifdef GRAIN_EVOLUTION
        for(int s=0;s<GRAIN_NUM_SPECIES;s++) cell.CBE_DustSpeciesMass[s] += dt*cell.CBE_DustSpeciesMass_dt[s];
#endif
        if(cell.CBE_GrainNumber > 0 && m_cbe > 0) {
            double recovered = pow(m_cbe/cell.CBE_GrainNumber,1.0/3.0);
            *grain_size = (MyFloat)DMAX(grain_size_min,recovered);
        } else if(m_cbe > 0) {
            *grain_size = (MyFloat)DMAX(grain_size_min,*grain_size);
            cell.CBE_GrainNumber = m_cbe/((*grain_size)*(*grain_size)*(*grain_size));
        }
#ifdef GRAIN_EVOLUTION
        if(m_cbe > 0) {
            double species_sum=0;
            for(int s=0;s<GRAIN_NUM_SPECIES;s++) {cell.CBE_DustSpeciesMass[s]=DMAX(0.0,cell.CBE_DustSpeciesMass[s]); species_sum+=cell.CBE_DustSpeciesMass[s];}
            if(species_sum>0) for(int s=0;s<GRAIN_NUM_SPECIES;s++) cell.CBE_DustSpeciesMass[s]*=m_cbe/species_sum;
            if(grain_composition && species_sum>0)
                for(int s=0;s<GRAIN_NUM_SPECIES;s++) grain_composition[s]=(MyFloat)(cell.CBE_DustSpeciesMass[s]/m_cbe);
        }
#endif
    }
#else
    (void)grain_size; (void)grain_size_min; (void)grain_composition;
#endif
    for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++)
        for(int km = 0; km < CBE_INTEGRATOR_NMOMENTS; km++)
            cell.CBE_basis_moments_pred[kb][km] = cell.CBE_basis_moments[kb][km];
}

KOKKOS_INLINE_FUNCTION
void cbe_boost_gas_cell_moments(struct gas_cell_data &cell, const double dw[3])
{
    for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++)
        if(cell.CBE_basis_moments[kb][0] > 0)
            cbe_boost_absolute_moment_row(cell.CBE_basis_moments[kb], dw);
}

KOKKOS_INLINE_FUNCTION
void cbe_sync_gas_pred_to_conserved(struct gas_cell_data &cell)
{
    for(int kb = 0; kb < CBE_INTEGRATOR_NBASIS; kb++)
        for(int km = 0; km < CBE_INTEGRATOR_NMOMENTS; km++)
            cell.CBE_basis_moments_pred[kb][km] = cell.CBE_basis_moments[kb][km];
}
#endif


#ifdef CBE_INTEGRATOR_OWN_MESH
/* Donor-trial helper for the aggregate outflow-budget limiter.
 * Tests whether ALL candidate donors stay row-local realizable when fraction
 * f of the excess is redistributed from basis a. A file-scope
 * KOKKOS_INLINE_FUNCTION (rather than a captured lambda inside
 * cbe_apply_basis_outflow_budget) is device-portable under CUDA/HIP, where a
 * captured C++ lambda inside another KOKKOS_INLINE_FUNCTION is a portability
 * hazard.
 *
 * Inputs:
 *   pi          particle (read-only access to moments + moments_dt + Vel)
 *   dt          drift-kick step length
 *   V_old[3]    canonical frame for the absolute-round-trip (== pi.Vel; EXACT
 *               for row-local realizability by frame-invariance)
 *   is_cand[]   per-basis candidate flag set by the limiter loop
 *   cap_b[]     per-basis capacity weights (mass-floor-deducted)
 *   C_sum       Sum of capacities (> 0 on entry, checked by caller)
 *   excess[]    saved-outflow rates per moment slot (positive for slot 0)
 *   f           trial fraction in [0, 1]
 *
 * Returns true iff every candidate donor's projected post-update state
 * (existing rate + limiter correction * dt, frame-converted via V_old) is
 * mass-positive AND row-local realizable. */
KOKKOS_INLINE_FUNCTION
static bool cbe_outbudget_trial_donors_realizable(
    const struct particle_data& pi,
    double dt,
    const double V_old[3],
    const bool   is_cand[CBE_INTEGRATOR_NBASIS],
    const double cap_b[CBE_INTEGRATOR_NBASIS],
    double C_sum,
    const double excess[CBE_INTEGRATOR_NMOMENTS],
    double f)
{
    for(int b = 0; b < CBE_INTEGRATOR_NBASIS; b++) {
        if(!is_cand[b]) continue;
        const double w_b = cap_b[b] / C_sum;
        double m_b_abs;
        double p_abs[3];
        double T_abs[3][3];
        double Q_abs[3];
        cbe_relative_row_to_absolute(pi.CBE_basis_moments[b], V_old,
                                      &m_b_abs, p_abs, T_abs, Q_abs);
        double rate_corr[CBE_INTEGRATOR_NMOMENTS];
        for(int k = 0; k < CBE_INTEGRATOR_NMOMENTS; k++) {
            rate_corr[k] = pi.CBE_basis_moments_dt[b][k] - w_b * f * excess[k];
        }
        m_b_abs += dt * rate_corr[0];
        if(!(m_b_abs > 0)) return false;
        for(int aa = 0; aa < NUMDIMS; aa++) {
            p_abs[aa] += dt * cbe_basis_p_r(rate_corr, aa);
        }
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
        for(int aa = 0; aa < NUMDIMS; aa++) {
            T_abs[aa][aa] += dt * cbe_basis_T_r(rate_corr, aa, aa);
            for(int bb = aa+1; bb < NUMDIMS; bb++) {
                const double dT_ab = dt * cbe_basis_T_r(rate_corr, aa, bb);
                T_abs[aa][bb] += dT_ab; T_abs[bb][aa] += dT_ab;
            }
        }
#endif
#if defined(CBE_INTEGRATOR_HEATFLUX)
        for(int aa = 0; aa < NUMDIMS; aa++) {
            Q_abs[aa] += dt * cbe_basis_q_r(rate_corr, aa);
        }
#endif
        double row_proj[CBE_INTEGRATOR_NMOMENTS];
        cbe_absolute_to_relative_row(m_b_abs, p_abs, T_abs, Q_abs, V_old, row_proj);
        if(!cbe_basis_row_is_realizable(row_proj, CBE_REPAIR_EPS_M_REL)) return false;
    }
    return true;
}


/* Aggregate per-basis outflow-budget limiter. For each basis a whose dt*outflow_rate
 * exceeds f_out * m_a, scale the outflow rates by c = f_out*m_a/dt/Udot_out0
 * and redistribute the saved (1-c)*Udot_out among capacity-weighted donor
 * bases (b != a). Cell-summed dt-accumulator is preserved exactly by
 * construction (every excess[k] added to basis a is subtracted from donors
 * weighted to sum to excess[k]).
 *
 * Inputs read:
 *   pi.CBE_basis_moments[b][0]     current mass per basis
 *   pi.CBE_basis_out_rate_dt[a][k] cumulative outgoing-only flux (stored
 *                                  NEGATIVE; -ledger -> positive out rate)
 *   pi.CBE_basis_moments_dt[b][k]  full net flux rate (existing) -- used by
 *                                  the projected-donor realizability check
 *                                  (the donor check MUST include donor's
 *                                  existing rate, not just the limiter
 *                                  correction)
 *   pi.Vel                         V_old for the frame round-trip
 *
 * Inputs modified:
 *   pi.CBE_basis_moments_dt[][]    a += excess[k]; donors -= w_b * f * excess[k]
 *
 * Frame-consistency for the donor PSD check (EXACT, not
 * approximate): row-local realizability `M = m*T - p p^T PSD` is
 * frame-invariant under affine velocity transforms when the absolute<->relative
 * conversion uses the SAME V on both sides. Using V_old here is therefore
 * the right choice -- not an approximation. The drift-kick will later use
 * V_new = MMV from the post-update MMV; the V_new drift does not affect
 * row-local realizability per the same invariance.
 *
 * Projected donor state INCLUDES donor's existing rate:
 *   U_abs_proj[b] = U_abs_old[b] + dt * (CBE_basis_moments_dt[b] + apply_to_b)
 * NOT just dt * apply_to_b. This catches the failure where a donor is
 * current-state realizable but already near overdrain from its own flux
 * and the limiter's added load tips it past the realizability edge.
 *
 * Bisection on f: if full donation (f=1) breaks any donor's projected
 * realizability, bisect f down to the largest fraction that keeps all
 * donors realizable. The (1-f)*excess REMAINDER is left uncapped on basis
 * a's net rate (a loses more mass than dm_allowed would ideally permit but
 * still less than uncapped); reported via diag->n_donor_limited. NO silent
 * pretense that the cap fully protected basis a.
 *
 * Failure modes (printf/counter only -- NO endrun, NO new diagnostic
 * columns):
 *   NO_DONOR        : no eligible candidate basis (NBASIS=1 effective or
 *                     all bases at floor). Basis a stays UNCAPPED.
 *   DONOR_LIMITED   : bisection found f<1; partial cap applied + remainder
 *                     uncapped. Counted.
 *
 * Diag is nullable. Returns max-severity status code observed.
 *
 * This helper deliberately avoids any new endrun codes. */
KOKKOS_INLINE_FUNCTION
static int cbe_apply_basis_outflow_budget(
    struct particle_data& pi,
    double dt,
    struct CbeOutflowBudgetDiag *diag)
{
    int status = CBE_OUTBUDGET_OK;
    if(!(dt > 0)) return status;

    const double V_old[3] = { pi.Vel[0], pi.Vel[1], pi.Vel[2] };
    const double f_out    = CBE_OUTFLOW_BUDGET_FRAC;
    const double m_floor  = CBE_OUTFLOW_BUDGET_MIN_DONOR_MASS;

    /* Donor projected-realizability test is in the standalone
     * cbe_outbudget_trial_donors_realizable helper above (file-scope
     * KOKKOS_INLINE_FUNCTION; device-portable). */

    for(int a = 0; a < CBE_INTEGRATOR_NBASIS; a++) {
        const double m_a       = pi.CBE_basis_moments[a][0];
        const double Udot_out0 = -pi.CBE_basis_out_rate_dt[a][0]; /* positive outflow rate */
        if(!(m_a > 0) || !(Udot_out0 > 0) || !isfinite(m_a) || !isfinite(Udot_out0)) continue;

        const double dm_out     = dt * Udot_out0;
        const double dm_allowed = f_out * m_a;
        const double pre_of     = dm_out / m_a;
        if(diag && pre_of > diag->max_pre_out_frac_seen) diag->max_pre_out_frac_seen = pre_of;
        if(dm_out <= dm_allowed) continue;   /* basis a within budget */

        const double c = dm_allowed / dm_out;            /* c in (0, 1) */
        const double one_minus_c = 1.0 - c;
        double excess[CBE_INTEGRATOR_NMOMENTS];
        for(int k = 0; k < CBE_INTEGRATOR_NMOMENTS; k++) {
            excess[k] = one_minus_c * (-pi.CBE_basis_out_rate_dt[a][k]);
        }

        /* Build candidate-donor set with capacity weights. Capacity is the
         * conservative v1 form `max(0, m_b - m_floor)` -- documented as not
         * mathematically optimal but the projected-state bisection below is
         * the safety rail. */
        bool   is_cand[CBE_INTEGRATOR_NBASIS];
        double cap_b[CBE_INTEGRATOR_NBASIS];
        double C_sum = 0.0;
        for(int b = 0; b < CBE_INTEGRATOR_NBASIS; b++) {
            is_cand[b] = false; cap_b[b] = 0.0;
            if(b == a) continue;
            const double m_b = pi.CBE_basis_moments[b][0];
            if(!(m_b > m_floor) || !isfinite(m_b)) continue;
            /* current-state quick filter; the real check is the projected one below */
            if(!cbe_basis_row_is_realizable(pi.CBE_basis_moments[b], CBE_REPAIR_EPS_M_REL)) continue;
            const double cap = m_b - m_floor;
            if(!(cap > 0)) continue;
            is_cand[b] = true; cap_b[b] = cap; C_sum += cap;
        }
        if(!(C_sum > 0)) {
            if(diag) diag->n_donor_failures++;
            status = (status > CBE_OUTBUDGET_NO_DONOR) ? status : CBE_OUTBUDGET_NO_DONOR;
            continue;   /* basis a uncapped */
        }

        /* Find largest f in [0,1] with all donors projected-realizable. The
         * trial helper is file-scope KOKKOS_INLINE_FUNCTION (above) for
         * device portability. */
        double f_lo;
        if(cbe_outbudget_trial_donors_realizable(pi, dt, V_old, is_cand, cap_b, C_sum, excess, 1.0)) {
            f_lo = 1.0;
        } else {
            f_lo = 0.0;
            double f_hi = 1.0;
            for(int iter = 0; iter < 40; iter++) {
                const double f_mid = 0.5 * (f_lo + f_hi);
                if(cbe_outbudget_trial_donors_realizable(pi, dt, V_old, is_cand, cap_b, C_sum, excess, f_mid))
                    f_lo = f_mid;
                else
                    f_hi = f_mid;
                if((f_hi - f_lo) < 1e-14) break;
            }
        }

        /* set at f=f_lo. The (1-f_lo)*excess REMAINDER stays on basis a's
         * net rate uncapped -- explicitly NOT a hidden full cap. */
        for(int k = 0; k < CBE_INTEGRATOR_NMOMENTS; k++) {
            pi.CBE_basis_moments_dt[a][k] += f_lo * excess[k];
            for(int b = 0; b < CBE_INTEGRATOR_NBASIS; b++) {
                if(!is_cand[b]) continue;
                const double w_b = cap_b[b] / C_sum;
                pi.CBE_basis_moments_dt[b][k] -= w_b * f_lo * excess[k];
            }
        }

        if(f_lo >= 1.0 - 1e-15) {
            if(diag) diag->n_capped_bases++;
            status = (status >= CBE_OUTBUDGET_APPLIED) ? status : CBE_OUTBUDGET_APPLIED;
        } else {
            if(diag) { diag->n_donor_limited++; diag->n_donor_failures++; }
            status = (status > CBE_OUTBUDGET_DONOR_LIMITED) ? status : CBE_OUTBUDGET_DONOR_LIMITED;
        }
    }

    return status;
}


/* SSOT frame round-trip used by the conserved CBE drift-kick (and, later,
 * the predictor). Encapsulates kick Steps 1-5: read RELATIVE basis rows in
 * the V_old frame, convert to ABSOLUTE, apply the absolute-frame moment rate
 * scaled by `coeff` (= nfac*dt for the conserved kick), derive V_new from the
 * updated mass-weighted-mean basis velocity, and convert back to RELATIVE
 * storage in the V_new frame. `rate` is an ABSOLUTE-frame rate array (e.g.
 * CBE_basis_moments_dt). In-place use (src_rows == dst_rows) is safe: every
 * source row is read into locals before any destination row is written.
 * V_new is computed 3-wide (inactive dims default to 0, or V_old in the
 * m<=0 fallback); the caller decides which components to write. */
KOKKOS_INLINE_FUNCTION
static void cbe_apply_moment_rate_framecorrect(
    const double src_rows[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS],
    const double V_old[3],
    const double rate[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS],
    double coeff,
    double dst_rows[CBE_INTEGRATOR_NBASIS][CBE_INTEGRATOR_NMOMENTS],
    double V_new[3])
{
    /* Step 1+2: relative storage (V_old frame) -> absolute per basis. */
    double m_b_arr[CBE_INTEGRATOR_NBASIS];
    double p_abs_arr[CBE_INTEGRATOR_NBASIS][3];
    double T_abs_arr[CBE_INTEGRATOR_NBASIS][3][3];
    double Q_abs_arr[CBE_INTEGRATOR_NBASIS][3];
    for(int j=0;j<CBE_INTEGRATOR_NBASIS;j++) {
        cbe_relative_row_to_absolute(src_rows[j], V_old,
                                     &m_b_arr[j], p_abs_arr[j], T_abs_arr[j], Q_abs_arr[j]);
    }

    /* Step 3: apply coeff * absolute-frame rate. */
    double m_new_total = 0;
    double p_abs_new_total[3] = {0,0,0};
    for(int j=0;j<CBE_INTEGRATOR_NBASIS;j++) {
        m_b_arr[j] += coeff * rate[j][0];
        m_new_total += m_b_arr[j];
        for(int a=0;a<NUMDIMS;a++) {
            p_abs_arr[j][a] += coeff * cbe_basis_p_r(rate[j], a);
            p_abs_new_total[a] += p_abs_arr[j][a];
        }
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
        for(int a=0;a<NUMDIMS;a++) {
            T_abs_arr[j][a][a] += coeff * cbe_basis_T_r(rate[j], a, a);
            for(int b=a+1;b<NUMDIMS;b++) {
                const double dT_ab = coeff * cbe_basis_T_r(rate[j], a, b);
                T_abs_arr[j][a][b] += dT_ab; T_abs_arr[j][b][a] += dT_ab;
            }
        }
#endif
#if defined(CBE_INTEGRATOR_HEATFLUX)
        /* Q is the raw contracted third moment about the ORIGIN, so its
         * absolute-frame value advances by the absolute-frame rate exactly like
         * p and T; V_new (mass-weighted mean) is unchanged by q. */
        for(int a=0;a<NUMDIMS;a++) {
            Q_abs_arr[j][a] += coeff * cbe_basis_q_r(rate[j], a);
        }
#endif
    }

    /* Step 4: V_new = mass-weighted-mean basis velocity (defensive copy of
     * V_old when total mass is non-positive). */
    V_new[0] = 0; V_new[1] = 0; V_new[2] = 0;
    if(m_new_total > 0) {
        for(int a=0;a<NUMDIMS;a++) V_new[a] = p_abs_new_total[a] / m_new_total;
    } else {
        for(int a=0;a<3;a++) V_new[a] = V_old[a];
    }

    /* Step 5: absolute -> relative storage in the V_new frame. */
    for(int j=0;j<CBE_INTEGRATOR_NBASIS;j++) {
        cbe_absolute_to_relative_row(m_b_arr[j], p_abs_arr[j], T_abs_arr[j], Q_abs_arr[j],
                                     V_new, dst_rows[j]);
    }
}

/* GPU-callable per-particle drift-kick update for the CBE integrator.
 * Mirrors do_cbe_drift_kick() in cbe_integrator.cc but takes an explicit
 * particle ref so it runs in both CPU and GPU (Kokkos) contexts.
 *
 * Cell-state realizability is handled by a single call to
 * cbe_repair_cell_conservative_basis_states, following the absolute
 * round-trip (nfac + frame conversion + V_new derivation).
 *
 * *dT_out (nullable) receives the sum-over-bases trace-delta from PSD
 * projections inside the repair helper; caller passes nullptr to skip
 * diagnostic bookkeeping. The relative basis momenta sum to zero after the
 * kick; the particle's own momentum changes by Mass*(V_new-V_old), which is
 * added to pi.dp. */
KOKKOS_INLINE_FUNCTION
static void do_cbe_drift_kick_kernel(struct particle_data& pi, double dt,
                                     double *dT_out,
                                     double meff_floor_frac, CbeQClampStats *qc_out,
                                     double cf_a2inv)
{
    /* Finite absolute-update round-trip.
     * (meff_floor_frac + qc_out feed the HEATFLUX q-realizability clamp; both
     * are inert / ignored when HEATFLUX is off.)
     *
     * Per particle, per step:
     *   1. Read RELATIVE storage in current pi.Vel frame (V_old).
     *   2. Convert each basis row to ABSOLUTE (m, p_abs, T_abs) via the
     *      SSOT cbe_relative_row_to_absolute helper.
     *   3. Apply dt * dt_accumulator IN ABSOLUTE FRAME (the flux deposited
     *      the rates there; postgrav now leaves them in absolute except for
     *      a mass-closure safety net).
     *   4. Derive V_new from updated mass-weighted-mean basis velocity:
     *         V_new[k] = Σ_b p_abs_new_b[k] / Σ_b m_new_b
     *      This makes Σ p_rel = 0 exact by construction after step 5 and
     *      eliminates the need to inject a_cbe into pi.GravAccel.
     *   5. Convert ABSOLUTE → RELATIVE storage in V_new frame via the SSOT
     *      cbe_absolute_to_relative_row helper.
     *   6. Set pi.Vel = V_new (CBE-induced bulk velocity is now derived,
     *      NOT routed through GravAccel; gravity kicks are independent).
     *   7. Conservative cell-state realizability repair via SSOT helper
     *      cbe_repair_cell_conservative_basis_states.
     *
     * The nfac rate-limit (capping per-basis |dm|/m at 0.75) is preserved
     * from the legacy operator as a robustness safeguard. The legacy
     * mass + momentum closure corrections (per-basis subtraction of
     * m_b/M_total · dmom_tot[k]) are subsumed by step 4: deriving V_new
     * from the updated MMV gives Σ p_rel = 0 by construction; mass closure
     * is already enforced upstream by postgrav.
     *
     * dT_out (nullable) accumulates the sum-over-bases trace-delta from
     * PSD projections inside the Step 7 repair helper (for
     * cbe_diagnostics.txt col-8). The repair preserves Σ p_rel (projection
     * only touches stress slots), so the relative basis momenta still sum to
     * zero; the bulk momentum change is recorded in step 6. */

    /* Aggregate outflow-budget limiter.
     * Runs BEFORE nfac so subsequent steps operate on the capped rates.
     * No-op on the cold/warm 1D smoke tests we validate against (basis
     * outflows are well within f_out*m_a); fires only in the scratch-basis
     * runaway regime it was designed for. */
    {
        struct CbeOutflowBudgetDiag obdiag_local{};
        int obstatus = cbe_apply_basis_outflow_budget(pi, dt, &obdiag_local);
#ifdef CBE_INTEGRATOR_OUTBUDGET_VERBOSE
        /* Opt-in verbose smoke verification: default OFF.
         * Enable by adding CBE_INTEGRATOR_OUTBUDGET_VERBOSE to Config.sh and
         * grep stdout for "[CBE outbudget]" -- zero hits on clean smoke =
         * limiter did not fire. Device-safe printf (no fflush/endrun). */
        if(obdiag_local.n_capped_bases > 0 || obdiag_local.n_donor_limited > 0
                                            || obdiag_local.n_donor_failures > 0) {
            printf("[CBE outbudget] ID=%lld caps=%lld donor_lim=%lld donor_fail=%lld "
                   "max_pre_out_frac=%.3e status=%d\n",
                   (long long)pi.ID,
                   (long long)obdiag_local.n_capped_bases,
                   (long long)obdiag_local.n_donor_limited,
                   (long long)obdiag_local.n_donor_failures,
                   obdiag_local.max_pre_out_frac_seen, obstatus);
        }
#else
        (void)obstatus;
#endif
    }

    /* Step 0 (preserved): nfac rate-limit on per-basis mass change. */
    double dmass_tot = 0;
    for(int j=0;j<CBE_INTEGRATOR_NBASIS;j++) dmass_tot += dt * pi.CBE_basis_moments_dt[j][0];
    const double minv = (pi.Mass > 0) ? 1.0 / pi.Mass : 0.0;
    double biggest_dm = 1.e10;
    for(int j=0;j<CBE_INTEGRATOR_NBASIS;j++) {
        const double m_b = pi.CBE_basis_moments[j][0];
        if(!(m_b > 0)) continue;
        const double q = (dt*pi.CBE_basis_moments_dt[j][0] - m_b*minv*dmass_tot)
                       / (m_b * (1.0 + minv*dmass_tot));
        if(!isnan(q) && q < biggest_dm) biggest_dm = q;
    }
    double nfac = 1.0;
    if(biggest_dm < -0.75) nfac = -0.75 / biggest_dm;

    /* Steps 1-5 via the SSOT frame round-trip helper: read RELATIVE storage
     * in the V_old=pi.Vel frame, convert to ABSOLUTE, apply the nfac-limited
     * absolute-frame rate (coeff = nfac*dt), derive V_new from the updated
     * mass-weighted-mean basis velocity, and convert back to RELATIVE storage
     * in the V_new frame. In-place (src==dst==pi.CBE_basis_moments) is safe. */
    const double V_old[3] = { pi.Vel[0], pi.Vel[1], pi.Vel[2] };
    double V_new[3];
    cbe_apply_moment_rate_framecorrect(pi.CBE_basis_moments, V_old,
                                       pi.CBE_basis_moments_dt, nfac * dt,
                                       pi.CBE_basis_moments, V_new);

    /* Step 6: pi.Vel <- V_new (CBE-induced bulk velocity, derived not
     * GravAccel-injected). Gravity kicks against pi.GravAccel remain
     * independent and apply only EXTERNAL gravitational acceleration.
     * The momentum change goes into pi.dp, as every kick records it, so the
     * tree nodes' mean velocities follow this particle. */
    for(int a=0;a<NUMDIMS;a++) {pi.dp[a] += pi.Mass * (V_new[a] - V_old[a]); pi.Vel[a] = V_new[a];}

    /* Step 7: conservative cell-state realizability repair via the single
     * SSOT helper defined above. Operates on the now-frame-consistent
     * relative storage. */
    cbe_repair_cell_conservative_basis_states(pi, dT_out);
#if defined(CBE_INTEGRATOR_HEATFLUX)
    /* Heat-flux realizability clamp AFTER the m/p/T repair (operates on a
     * realizable rho,p,S; holds m/p/T exact, rewrites only Q). */
    const double dt_over_h=(pi.AGS_KernelRadius>MIN_REAL_NUMBER)?(cf_a2inv*dt/pi.AGS_KernelRadius):0.0;
    cbe_clamp_cell_heatflux_realizable(pi.CBE_basis_moments,meff_floor_frac,qc_out,dt_over_h);
#else
    (void)meff_floor_frac; (void)qc_out; (void)cf_a2inv;
#endif

    /* Predictor reset: after the conserved kick, snap the predicted state to
     * the new conserved state; subsequent drifts advance pred from here and
     * the flux reads pred. Writes ONLY the derived _pred fields (conserved
     * state untouched). NOTE: pi.Vel here is the current post-kick CBE frame —
     * do_the_kick has already applied gravity before this CBE kick, and V_new
     * was derived from that gravity-inclusive frame. So CBE_VelPred starts from
     * the current gravity-inclusive frame; the predictor adds only the gravity
     * increment over later drift intervals (no double counting). */
    for(int jp=0; jp<CBE_INTEGRATOR_NBASIS; jp++)
        for(int kp=0; kp<CBE_INTEGRATOR_NMOMENTS; kp++)
            pi.CBE_basis_moments_pred[jp][kp] = pi.CBE_basis_moments[jp][kp];
    for(int ap=0; ap<3; ap++) pi.CBE_VelPred[ap] = pi.Vel[ap];
}

/* Predicted-state drift for the adaptive-timestep CBE predictor. Advances the
 * derived (CBE_basis_moments_pred, CBE_VelPred) over a drift interval so an
 * active short-dt neighbor reading these sees an estimate of where this cell
 * WILL be, instead of its stale begin-of-step conserved reservoir (the cause
 * of the adaptive over-siphon). Mirrors do_cbe_drift_kick_kernel on the _pred
 * storage: gravity enters via the FRAME velocity V_old_pred (matching
 * do_the_kick's GravAccel*dt_gravkick update of pi.Vel, which the conserved
 * CBE kick then reads as V_old), then the SSOT frame round-trip applies the
 * last-active CBE moment rate over dt_drift, then a realizability repair on the
 * predicted rows. Writes ONLY the _pred fields; conserved state untouched.
 * dt_gravkick / dt_gravkick_pm come from the same get_gravkick_factor
 * machinery as the gas VelPred prediction (predict.cc). */
KOKKOS_INLINE_FUNCTION
static void do_cbe_predict_drift_kernel(struct particle_data& pi, double dt_drift,
                                        double dt_gravkick, double dt_gravkick_pm,
                                        double meff_floor_frac)
{
    if(!(pi.Mass > 0)) return;

    /* Fold the gravity drift into the frame velocity (NOT the relative
     * moments): a uniform velocity shift leaves each basis's central stress
     * invariant and only advects the mean. GravAccel*dt_gravkick (no cf_a2inv,
     * matching do_the_kick); PM long-range piece by analogy to gas VelPred. */
    double V_old_pred[3];
    for(int a=0;a<3;a++) V_old_pred[a] = pi.CBE_VelPred[a] + pi.GravAccel[a]*dt_gravkick;
#ifdef PMGRID
    for(int a=0;a<3;a++) V_old_pred[a] += pi.GravPM[a]*dt_gravkick_pm;
#else
    (void)dt_gravkick_pm;
#endif

    double V_new_pred[3];
    double pred_coeff = dt_drift;
    cbe_apply_moment_rate_framecorrect(pi.CBE_basis_moments_pred, V_old_pred,
                                       pi.CBE_basis_moments_dt, pred_coeff,
                                       pi.CBE_basis_moments_pred, V_new_pred);
    for(int a=0;a<3;a++) pi.CBE_VelPred[a] = V_new_pred[a];

    /* Realizability repair on the PREDICTED rows only (array-level core, never
     * the conserved-state wrapper). dT is local/discarded — predicted-repair
     * diagnostics stay out of cbe_diagnostics until the flux consumes pred. */
    double dT_pred = 0.0;
    cbe_repair_basis_states_core(pi.CBE_basis_moments_pred, &dT_pred);
    (void)dT_pred;
#if defined(CBE_INTEGRATOR_HEATFLUX)
    /* Keep the predicted state on the closure manifold too (the flux reads it);
     * telemetry discarded here, matching the predicted-repair convention. */
    CbeQClampStats qc_pred = {0, 0, 0.0, 0.0, 0.0};
    const double dt_over_h=(pi.AGS_KernelRadius>MIN_REAL_NUMBER)?(dt_drift/pi.AGS_KernelRadius):0.0;
    cbe_clamp_cell_heatflux_realizable(pi.CBE_basis_moments_pred,meff_floor_frac,&qc_pred,dt_over_h);
#else
    (void)meff_floor_frac;
#endif
}

/* GPU-callable per-particle post-gravity finalization for the CBE integrator.
 * This routine is minimal — it ONLY enforces basis-
 * mass closure (Σ_α dm_α/dt = 0 to FP) as a safety net. CBE bulk velocity
 * is NOT injected into pi.GravAccel anymore; the absolute round-trip in
 * do_cbe_drift_kick_kernel handles frame conversion and derives V_new from
 * the post-update mass-weighted-mean basis velocity.
 *
 * Moment ordering (unchanged): 0, x, y, z, xx, yy, zz, xy, xz, yz.
 *
 * Operations (pure i-side):
 *   - Sum dmom_tot[0] = Σ_α dm_α/dt across bases.
 *   - Subtract that residual from each basis's dm_α/dt weighted by m_α/M
 *     so the cell-summed mass rate is exactly zero (upstream MFM should
 *     deliver this to FP already; this is the safety net).
 *   - Leave all other dt-accumulator slots (momentum, stress) untouched —
 *     they stay in absolute frame for the drift-kick round-trip to consume.
 */
KOKKOS_INLINE_FUNCTION
static void do_cbe_postgravity_kernel(struct particle_data& pi)
{
    const volatile int is_rad = CBE_INTEGRATOR_RAD_DOES_TYPE(pi.Type);
    if(is_rad) return;
    /* The OLD postgrav (a) injected a_cbe into
     * pi.GravAccel — routing CBE bulk velocity through the gravity kick —
     * and (b) converted dt-accumulator's per-basis dp_abs/dT_abs to relative
     * frame using a continuous-time differential formula. Both were
     * structural bugs: (a) double-counted CBE bulk velocity, and (b) lacked
     * the O(dt²) finite-step terms needed for V-changing-during-step accuracy.
     *
     * The new design moves the frame conversion into a finite absolute
     * round-trip inside do_cbe_drift_kick_kernel (see SSOT helpers
     * cbe_relative_row_to_absolute / cbe_absolute_to_relative_row above).
     * The flux already deposits dt-accumulator in absolute frame; postgrav
     * leaves those rates alone. CBE-induced bulk velocity is now derived
     * from the post-update mass-weighted-mean basis velocity inside the
     * drift-kick operator and written directly to pi.Vel. pi.GravAccel
     * carries ONLY external (real) gravitational acceleration.
     *
     * The only postgrav job left is mass-closure: enforce Σ_α dm_α/dt = 0
     * exactly as a safety net (upstream MFM should already deliver this
     * to machine eps). This is frame-invariant and is identical in absolute
     * and relative formulations. */
    double dmom_tot_mass = 0;
    for(int j=0;j<CBE_INTEGRATOR_NBASIS;j++) {
        dmom_tot_mass += pi.CBE_basis_moments_dt[j][0];
    }
    if(pi.Mass > 0) {
        const double m_inv = 1.0 / pi.Mass;
        for(int j=0;j<CBE_INTEGRATOR_NBASIS;j++) {
            pi.CBE_basis_moments_dt[j][0] -= pi.CBE_basis_moments[j][0] * (m_inv * dmom_tot_mass);
        }
    }
}
#endif /* CBE_INTEGRATOR_OWN_MESH */

#ifdef CBE_INTEGRATOR_RADIATION
KOKKOS_INLINE_FUNCTION
static void cbe_rad_symmetric_eigen(const double input[4][4], int n,
                                    double eigenvalue[4], double eigenvector[4][4])
{
    double a[4][4]={{0}};
    for(int i=0;i<n;i++) for(int j=0;j<n;j++) a[i][j]=input[i][j];
    for(int i=0;i<4;i++) for(int j=0;j<4;j++) eigenvector[i][j]=(i==j);
    for(int sweep=0;sweep<32;sweep++) {
        int p=0,q=1;
        double largest=0;
        for(int i=0;i<n;i++) for(int j=i+1;j<n;j++)
            if(fabs(a[i][j])>largest) { largest=fabs(a[i][j]); p=i; q=j; }
        double scale=1;
        for(int i=0;i<n;i++) scale+=fabs(a[i][i]);
        if(largest<=2.0e-15*scale) break;
        const double angle=0.5*atan2(2*a[p][q],a[q][q]-a[p][p]);
        const double c=cos(angle),s=sin(angle);
        for(int k=0;k<n;k++) {
            const double akp=a[k][p],akq=a[k][q];
            a[k][p]=c*akp-s*akq; a[k][q]=s*akp+c*akq;
        }
        for(int k=0;k<n;k++) {
            const double apk=a[p][k],aqk=a[q][k];
            a[p][k]=c*apk-s*aqk; a[q][k]=s*apk+c*aqk;
        }
        a[p][q]=a[q][p]=0;
        for(int k=0;k<n;k++) {
            const double vkp=eigenvector[k][p],vkq=eigenvector[k][q];
            eigenvector[k][p]=c*vkp-s*vkq;
            eigenvector[k][q]=s*vkp+c*vkq;
        }
    }
    for(int i=0;i<n;i++) eigenvalue[i]=a[i][i];
    for(int i=0;i<n-1;i++) for(int j=i+1;j<n;j++) if(eigenvalue[j]<eigenvalue[i]) {
        const double x=eigenvalue[i]; eigenvalue[i]=eigenvalue[j]; eigenvalue[j]=x;
        for(int k=0;k<n;k++) { const double y=eigenvector[k][i]; eigenvector[k][i]=eigenvector[k][j]; eigenvector[k][j]=y; }
    }
}

KOKKOS_INLINE_FUNCTION
static void cbe_rad_repair_row(double row[9])
{
    const double E=row[0];
    if(!(E>0) || !isfinite(E)) { for(int k=0;k<9;k++) row[k]=0; return; }
    double m[3]={row[1]/E,row[2]/E,row[3]/E};
    double m2=m[0]*m[0]+m[1]*m[1]+m[2]*m[2];
    if(!isfinite(m2)) { m[0]=m[1]=m[2]=0; m2=0; }
    if(m2>1) { const double f=1/sqrt(m2); for(int k=0;k<3;k++) m[k]*=f; m2=1; }
    double D[3][3]={{row[4]/E,row[6]/E,row[7]/E},
                    {row[6]/E,row[5]/E,row[8]/E},
                    {row[7]/E,row[8]/E,1-row[4]/E-row[5]/E}};
    double C4[4][4]={{0}};
    for(int i=0;i<3;i++) for(int j=0;j<3;j++) C4[i][j]=D[i][j]-m[i]*m[j];
    double eval[4]={0},evec[4][4]={{0}};
    cbe_rad_symmetric_eigen(C4,3,eval,evec);
    const double target=DMAX(0.0,1-m2);
    double sorted[3]={eval[2],eval[1],eval[0]},theta=0,cumulative=0;
    int active=0;
    for(int j=0;j<3;j++) {
        cumulative+=sorted[j];
        const double trial=(cumulative-target)/(j+1);
        if(sorted[j]-trial>0 || (j==0 && target==0)) { active=j+1; theta=trial; }
    }
    if(target==0) { active=0; theta=sorted[0]; }
    double projected[3]={0};
    for(int j=0;j<3;j++) if(active>0) projected[j]=DMAX(0.0,eval[j]-theta);
    double sum=projected[0]+projected[1]+projected[2];
    if(sum>0) for(int j=0;j<3;j++) projected[j]*=target/sum;
    for(int i=0;i<3;i++) for(int j=0;j<3;j++) {
        D[i][j]=m[i]*m[j];
        for(int q=0;q<3;q++) D[i][j]+=projected[q]*evec[i][q]*evec[j][q];
    }
    row[1]=E*m[0]; row[2]=E*m[1]; row[3]=E*m[2];
    row[4]=E*D[0][0]; row[5]=E*D[1][1]; row[6]=E*D[0][1];
    row[7]=E*D[0][2]; row[8]=E*D[1][2];
}

/* Extrapolate an extensive radiation row through gradients of q=row/V_com.
 * One ray parameter multiplies every moment (and the optional IR entropy),
 * preserving proportional beam moments.  Backtracking keeps energy positive,
 * entropy non-negative, and the normalized moment matrix realizable before the
 * final roundoff repair. */
KOKKOS_INLINE_FUNCTION
static bool cbe_rad_row_realizable(const double row[9])
{
    /* Face slopes are intentionally stored as float.  The admissibility
     * backtracker must therefore tolerate float-level perturbations of a
     * rank-one boundary state; cbe_rad_repair_row() projects the accepted
     * face back onto the realizable set immediately afterwards. */
    const double tol=2.0e-6;
    const double E=row[0];
    if(!(E>0) || !isfinite(E)) return false;
    const double m[3]={row[1]/E,row[2]/E,row[3]/E};
    const double m2=m[0]*m[0]+m[1]*m[1]+m[2]*m[2];
    if(!isfinite(m2) || m2>1.0+tol) return false;
    const double D[3][3]={{row[4]/E,row[6]/E,row[7]/E},
                          {row[6]/E,row[5]/E,row[8]/E},
                          {row[7]/E,row[8]/E,1-row[4]/E-row[5]/E}};
    double C[4][4]={{0}},eval[4]={0},evec[4][4]={{0}};
    for(int i=0;i<3;i++) for(int j=0;j<3;j++) C[i][j]=D[i][j]-m[i]*m[j];
    cbe_rad_symmetric_eigen(C,3,eval,evec);
    return isfinite(eval[0]) && eval[0]>=-tol;
}

KOKKOS_INLINE_FUNCTION
static void cbe_rad_reconstruct_face_row(const double center[9], double V_com,
    const float *grad_q, const double offset[3], const double v_face_phys[3],
    double dt_phys, double cf_atime, double c_r, double S_center,
    const float *grad_s, double face[9], double &S_face)
{
    const double invV=(V_com>0)?1.0/V_com:0.0;
    double offset_pred[3]={offset[0],offset[1],offset[2]};
    if(center[0]>0 && dt_phys>0 && cf_atime>0) {
        for(int kd=0;kd<3;kd++) {
            const double reduced_flux=DMAX(-1.0,DMIN(1.0,center[1+kd]/center[0]));
            const double v_characteristic=c_r*reduced_flux;
            offset_pred[kd]-=0.5*dt_phys*(v_characteristic-v_face_phys[kd])/cf_atime;
        }
    }
    double q0[9],dq[9];
    for(int km=0;km<9;km++) {
        q0[km]=center[km]*invV;
        dq[km]=grad_q ? grad_q[3*km+0]*offset_pred[0]
                           +grad_q[3*km+1]*offset_pred[1]
                           +grad_q[3*km+2]*offset_pred[2] : 0.0;
    }
    const double s0=S_center*invV;
    const double ds=grad_s ? grad_s[0]*offset_pred[0]+grad_s[1]*offset_pred[1]+grad_s[2]*offset_pred[2] : 0.0;
    double alpha=1.0,trial[9];
    for(int it=0;it<24;it++) {
        for(int km=0;km<9;km++) trial[km]=(q0[km]+alpha*dq[km])*V_com;
        const double st=(s0+alpha*ds)*V_com;
        const bool ok=(trial[0]>=1.0e-10*DMAX(center[0],MIN_REAL_NUMBER))
                   && (st>=0) && cbe_rad_row_realizable(trial);
        if(ok) break;
        alpha*=0.5;
    }
    for(int km=0;km<9;km++) face[km]=(q0[km]+alpha*dq[km])*V_com;
    S_face=DMAX(0.0,(s0+alpha*ds)*V_com);
    cbe_rad_repair_row(face);
}

struct CbeRadMaterialFactors {
    double transmission, scattering, slab, slab_ext;
};

KOKKOS_INLINE_FUNCTION
static CbeRadMaterialFactors cbe_rad_material_factors(double dt, double chi_a, double chi_s)
{
    const double tau_a=DMAX(0.0,C_LIGHT_CODE_REDUCED*chi_a*dt);
    const double tau_s=DMAX(0.0,C_LIGHT_CODE_REDUCED*chi_s*dt);
    const double tau_ext=tau_a+tau_s;
    const double transmission=exp(-tau_a);
    const double scattering=exp(-tau_s);
    const double slab=(tau_a<1.e-5)?1-0.5*tau_a:((tau_a>100)?1/tau_a:(1-transmission)/tau_a);
    const double slab_ext=(tau_ext<1.e-5)?1-0.5*tau_ext:((tau_ext>100)?1/tau_ext:(1-transmission*scattering)/tau_ext);
    return {transmission,scattering,slab,slab_ext};
}

KOKKOS_INLINE_FUNCTION
static void cbe_rad_add_isotropic_energy(double row[9], double energy)
{
    row[0]+=energy;
    row[4]+=energy/3;
    row[5]+=energy/3;
}

/* Material exchange is measured relative to the full transport and emission
 * increment. Continuous inputs see the slab average of the absorption. */
template<typename Flux>
KOKKOS_INLINE_FUNCTION
static void cbe_rad_material_row_operator(double row[9], const Flux flux[9], double dt,
    const CbeRadMaterialFactors &f, const double v_material_phys[3], double emit,
    double &absorbed_energy, double delta_moment[3])
{
    const double energy_without_absorption=row[0]+dt*flux[0]+emit;
    double momentum_without_material[3];
    for(int kd=0;kd<3;kd++) momentum_without_material[kd]=row[1+kd]+dt*flux[1+kd];
    for(int km=0;km<9;km++) row[km]*=f.transmission;
    const double E=row[0];
    for(int kd=0;kd<3;kd++) {
        const double Meq=(4.0/3.0)*E*v_material_phys[kd]/C_LIGHT_CODE;
        row[1+kd]=Meq+(row[1+kd]-Meq)*f.scattering;
        row[1+kd]+=(4.0/3.0)*emit*f.slab*v_material_phys[kd]/C_LIGHT_CODE;
    }
    row[4]=E/3+(row[4]-E/3)*f.scattering;
    row[5]=E/3+(row[5]-E/3)*f.scattering;
    for(int km=6;km<9;km++) row[km]*=f.scattering;
    const double dE_flux=dt*f.slab*flux[0];
    row[0]+=dE_flux;
    for(int kd=0;kd<3;kd++) row[1+kd]+=dt*f.slab_ext*flux[1+kd];
    row[4]+=dE_flux/3+dt*f.slab_ext*(flux[4]-flux[0]/3);
    row[5]+=dE_flux/3+dt*f.slab_ext*(flux[5]-flux[0]/3);
    for(int km=6;km<9;km++) row[km]+=dt*f.slab_ext*flux[km];
    cbe_rad_add_isotropic_energy(row,emit*f.slab);
    cbe_rad_repair_row(row);
    absorbed_energy=DMAX(0.0,energy_without_absorption-row[0]);
    for(int kd=0;kd<3;kd++) delta_moment[kd]=row[1+kd]-momentum_without_material[kd];
}

KOKKOS_INLINE_FUNCTION
static void cbe_rad_decompose_s2(const double input[9], double &eta_iso,
                                 int &n_atoms, double w_atom[4], double n_atom[4][3])
{
    double row[9]; for(int k=0;k<9;k++) row[k]=input[k];
    eta_iso=0; n_atoms=0;
    for(int a=0;a<4;a++) { w_atom[a]=0; for(int k=0;k<3;k++) n_atom[a][k]=0; }
    if(!(row[0]>0)) { eta_iso=1; return; }
    const double E=row[0],r3=sqrt(3.0);
    double H[4][4]={{1,row[1]/E,row[2]/E,row[3]/E},
      {row[1]/E,row[4]/E,row[6]/E,row[7]/E},
      {row[2]/E,row[6]/E,row[5]/E,row[8]/E},
      {row[3]/E,row[7]/E,row[8]/E,1-row[4]/E-row[5]/E}};
    double A[4][4];
    for(int i=0;i<4;i++) for(int j=0;j<4;j++) A[i][j]=H[i][j]*(i?r3:1)*(j?r3:1);
    double ae[4],av[4][4]; cbe_rad_symmetric_eigen(A,4,ae,av);
    eta_iso=DMIN(1.0,DMAX(0.0,ae[0]));
    double R[4][4];
    for(int i=0;i<4;i++) for(int j=0;j<4;j++)
        R[i][j]=H[i][j]-eta_iso*((i==j) ? (i?1.0/3.0:1.0) : 0.0);
    double re[4],rv[4][4]; cbe_rad_symmetric_eigen(R,4,re,rv);
    double L[4][4]={{0}}; int rank=0;
    const double rscale=1+fabs(R[0][0])+fabs(R[1][1])+fabs(R[2][2])+fabs(R[3][3]);
    for(int q=0;q<4;q++) if(re[q]>2.0e-14*rscale) {
        const double s=sqrt(re[q]); for(int i=0;i<4;i++) L[i][rank]=s*rv[i][q]; rank++;
    }
    for(int t=0;t<rank-1;t++) {
        int p=-1,q=-1;
        for(int a=t;a<rank;a++) {
            double d=L[0][a]*L[0][a]; for(int k=1;k<4;k++) d-=L[k][a]*L[k][a];
            if(d<=0 && p<0) p=a; if(d>=0 && q<0) q=a;
        }
        if(p<0 || q<0) break;
        if(p==q) { if(p!=t) for(int k=0;k<4;k++) { const double x=L[k][t]; L[k][t]=L[k][p]; L[k][p]=x; } continue; }
        if(p!=t) { for(int k=0;k<4;k++) { const double x=L[k][t]; L[k][t]=L[k][p]; L[k][p]=x; } if(q==t) q=p; }
        double a=0,b=0,d=0;
        for(int k=0;k<4;k++) { const double sign=(k==0)?1.0:-1.0; a+=sign*L[k][t]*L[k][t]; b+=sign*L[k][t]*L[k][q]; d+=sign*L[k][q]*L[k][q]; }
        const double phi=0.5*atan2(2*b,a-d),cp=cos(phi),sp=sin(phi);
        const double hi=0.5*(a+d)+sqrt(DMAX(0.0,0.25*(a-d)*(a-d)+b*b));
        const double lo=a+d-hi,den=DMAX(hi-lo,MIN_REAL_NUMBER);
        const double x=sqrt(DMAX(0.0,-lo/den)),y=sqrt(DMAX(0.0,hi/den));
        const double c=x*cp+y*(-sp),s=x*sp+y*cp;
        for(int k=0;k<4;k++) { const double u=L[k][t],v=L[k][q]; L[k][t]=c*u+s*v; L[k][q]=-s*u+c*v; }
    }
    for(int a=0;a<rank;a++) {
        if(L[0][a]<0) for(int k=0;k<4;k++) L[k][a]=-L[k][a];
        const double w=L[0][a]*L[0][a]; if(!(w>0)) continue;
        w_atom[n_atoms]=w;
        for(int k=0;k<3;k++) n_atom[n_atoms][k]=L[k+1][a]/L[0][a];
        n_atoms++;
    }
    for(int a=0;a<n_atoms-1;a++) for(int b=a+1;b<n_atoms;b++) {
        volatile int swap=(w_atom[b]>w_atom[a]);
        if(!swap && w_atom[b]==w_atom[a]) for(int k=0;k<3;k++) if(n_atom[b][k]!=n_atom[a][k]) { swap=n_atom[b][k]<n_atom[a][k]; break; }
        if(swap) { const double w=w_atom[a]; w_atom[a]=w_atom[b]; w_atom[b]=w; for(int k=0;k<3;k++) { const double x=n_atom[a][k]; n_atom[a][k]=n_atom[b][k]; n_atom[b][k]=x; } }
    }
}

KOKKOS_INLINE_FUNCTION
static void cbe_rad_half_flux(const double input[9], double inv_V_phys,
                              const double N_out[3], double beta_F, double c_r,
                              double flux_out[9], double &flux_E_frac_out)
{
    for(int k=0;k<9;k++) flux_out[k]=0; flux_E_frac_out=0;
    double row[9]; for(int k=0;k<9;k++) row[k]=input[k]; cbe_rad_repair_row(row);
    const double e=row[0]*inv_V_phys; if(!(e>0) || !(c_r>0)) return;
    double eta,w[4],n[4][3]; int na; cbe_rad_decompose_s2(row,eta,na,w,n);
    const double s=DMIN(1.0,DMAX(-1.0,beta_F));
    const double J0=0.5*(1-s)*(0.5*(1+s)-beta_F);
    const double J1=0.5*(1-s)*((1+s+s*s)/3.0-0.5*beta_F*(1+s));
    const double J2=0.5*(1-s)*((1+s+s*s+s*s*s)/4.0-beta_F*(1+s+s*s)/3.0);
    const double pref=c_r*e*eta,JT=0.5*(J0-J2);
    flux_out[0]+=pref*J0;
    for(int k=0;k<3;k++) flux_out[1+k]+=pref*J1*N_out[k];
    double T[3][3]; for(int i=0;i<3;i++) for(int j=0;j<3;j++) T[i][j]=pref*(J2*N_out[i]*N_out[j]+JT*((i==j)-N_out[i]*N_out[j]));
    flux_out[4]+=T[0][0]; flux_out[5]+=T[1][1]; flux_out[6]+=T[0][1]; flux_out[7]+=T[0][2]; flux_out[8]+=T[1][2];
    for(int a=0;a<na;a++) {
        const double mu=n[a][0]*N_out[0]+n[a][1]*N_out[1]+n[a][2]*N_out[2];
        const double f=c_r*e*w[a]*DMAX(0.0,mu-beta_F);
        flux_out[0]+=f; for(int k=0;k<3;k++) flux_out[1+k]+=f*n[a][k];
        flux_out[4]+=f*n[a][0]*n[a][0]; flux_out[5]+=f*n[a][1]*n[a][1];
        flux_out[6]+=f*n[a][0]*n[a][1]; flux_out[7]+=f*n[a][0]*n[a][2]; flux_out[8]+=f*n[a][1]*n[a][2];
    }
    flux_E_frac_out=flux_out[0]/(c_r*e);
}

KOKKOS_INLINE_FUNCTION
static void cbe_rad_ugks_face_flux(const double row_i[9], const double row_j[9],
    double inv_V_i_phys, double inv_V_j_phys, const double N_out[3], const double dp_hat[3],
    double e_i_center_phys, double e_j_center_phys,
    double beta_geom, double beta_eq,
    double c_r, double rho_i_phys, double rho_j_phys, double kappa_i,
    double kappa_j, double dt_i, double dt_j,
    double dx_phys, double S_i, double S_j, double flux_out[9], double &flux_S_out)
{
    double fi[9],fj[9],frac_i,frac_j,N_in[3]={-N_out[0],-N_out[1],-N_out[2]};
    cbe_rad_half_flux(row_i,inv_V_i_phys,N_out,beta_geom,c_r,fi,frac_i);
    cbe_rad_half_flux(row_j,inv_V_j_phys,N_in,-beta_geom,c_r,fj,frac_j);
    const double li=c_r*DMAX(0.0,rho_i_phys*kappa_i),lj=c_r*DMAX(0.0,rho_j_phys*kappa_j);
    const double lambda=(li>0 && lj>0)?2*li*lj/(li+lj):0;
    const double h=DMAX(0.0,DMIN(dt_i,dt_j)),z=lambda*h;
    const double ex=(z<50)?exp(-z):0;
    const double one_minus_ex=(z<1.0e-5)?z*(1-0.5*z+z*z/6):(1-ex);
    const double B=(z<1.0e-6)?1-0.5*z+z*z/6:(1-ex)/z;
    const double ei=row_i[0]*inv_V_i_phys,ej=row_j[0]*inv_V_j_phys,ef=0.5*(ei+ej);
    double equilibrium[9]={-c_r*beta_eq*ef,c_r*ef*N_out[0]/3,c_r*ef*N_out[1]/3,c_r*ef*N_out[2]/3,
                           -c_r*beta_eq*ef/3,-c_r*beta_eq*ef/3,0,0,0};
    const double normal_projection=N_out[0]*dp_hat[0]+N_out[1]*dp_hat[1]+N_out[2]*dp_hat[2];
    const double grad=(dx_phys>0)?((e_j_center_phys-e_i_center_phys)/dx_phys)*normal_projection:0;
    const double time_numerator=(z<1.0e-3)
        ? z*z*(1.0/6.0-z/12.0+z*z/40.0)
        : (1-2*B+ex);
    const double time_coeff=(lambda>0)?(time_numerator/lambda):0;
    const double diffusion=-c_r*c_r*time_coeff*grad/3;
    for(int k=0;k<9;k++) flux_out[k]=ex*(fi[k]-fj[k])+one_minus_ex*equilibrium[k];
    flux_out[0]+=diffusion;
    const double fourth=-c_r*c_r*time_coeff*grad/15;
    flux_out[4]+=fourth*(1+2*N_out[0]*N_out[0]);
    flux_out[5]+=fourth*(1+2*N_out[1]*N_out[1]);
    flux_out[6]+=fourth*(2*N_out[0]*N_out[1]); flux_out[7]+=fourth*(2*N_out[0]*N_out[2]); flux_out[8]+=fourth*(2*N_out[1]*N_out[2]);
    const double ratio_i=(row_i[0]>0)?S_i/row_i[0]:0,ratio_j=(row_j[0]>0)?S_j/row_j[0]:0;
    flux_S_out=flux_out[0]*((flux_out[0]>=0)?ratio_i:ratio_j);
}
#endif

#endif /* CBE_INTEGRATOR */

#endif /* CBE_INTEGRATOR_FUNCTIONS_H */
