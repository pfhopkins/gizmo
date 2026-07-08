/* cbe_moment_algebra.h — dependency-free CBE per-basis moment algebra:
 * slot layout + accessors, primitive<->moment conversion, and the SSOT
 * relative<->absolute frame transforms. Extracted verbatim from
 * cbe_integrator_functions.h so the transforms can be unit-tested
 * standalone (test/cbe_frame_transform) without the full GIZMO header
 * stack. Pure array math, no globals / particles / Kokkos types.
 *
 * Includer contract: define NUMDIMS, CBE_INTEGRATOR_NMOMENTS, MIN_REAL_NUMBER,
 * and the CBE_INTEGRATOR_* feature flags BEFORE including (GIZMO supplies them
 * via allvars.h; the unit test defines them directly). CBE_NSTRESS + the slot-
 * block boundary macros are defined here.
 *
 * Written by Phil Hopkins (phopkins@caltech.edu) for GIZMO.
 */
#ifndef CBE_MOMENT_ALGEBRA_H
#define CBE_MOMENT_ALGEBRA_H

#include <cmath>

#ifndef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline
#endif

#ifdef CBE_INTEGRATOR

/* Dimension-aware momentum-slot accessors. Stored basis-moment
 * row layout is row[0] = mass, row[1..NUMDIMS] = p_x..p_{NUMDIMS-1}, and
 * (under CBE_INTEGRATOR_SECONDMOMENT) row[1+NUMDIMS..NMOMENTS-1] = stress
 * tensor components. NMOMENTS shrinks in 1D/2D so the y/z momentum slots
 * literally don't exist in the array. These helpers read them as 0 and
 * silently drop the write, matching the hydro convention where Vel[1] /
 * Vel[2] etc. are simply zero in low-D. The 3-vector dot products and
 * vector intermediates downstream (dp[3], Vel[3], Face_Area_Vec[3])
 * remain 3-wide so the same flux/update math compiles for any NUMDIMS.
 * Compile-time NUMDIMS branch -> zero overhead at NUMDIMS=3. */
KOKKOS_INLINE_FUNCTION double cbe_basis_p_r(const double *row, int k) {
    return (k < NUMDIMS) ? row[1 + k] : 0.0;
}
KOKKOS_INLINE_FUNCTION void cbe_basis_p_w(double *row, int k, double val) {
    if(k < NUMDIMS) row[1 + k] = val;
}
KOKKOS_INLINE_FUNCTION void cbe_basis_p_a(double *row, int k, double val) {
    if(k < NUMDIMS) row[1 + k] += val;
}
KOKKOS_INLINE_FUNCTION void cbe_basis_p_load_3(const double *row, double p3[3]) {
    p3[0] = cbe_basis_p_r(row, 0);
    p3[1] = cbe_basis_p_r(row, 1);
    p3[2] = cbe_basis_p_r(row, 2);
}
KOKKOS_INLINE_FUNCTION void cbe_basis_p_store_3(double *row, const double p3[3]) {
    cbe_basis_p_w(row, 0, p3[0]);
    cbe_basis_p_w(row, 1, p3[1]);
    cbe_basis_p_w(row, 2, p3[2]);
}
KOKKOS_INLINE_FUNCTION void cbe_basis_v_load_3(const double *row, double v3[3]) {
    /* v = p/m for the basis. Returns zeros if m <= 0. */
    const double m = row[0];
    const double inv_m = (m > 0) ? 1.0 / m : 0.0;
    v3[0] = cbe_basis_p_r(row, 0) * inv_m;
    v3[1] = cbe_basis_p_r(row, 1) * inv_m;
    v3[2] = cbe_basis_p_r(row, 2) * inv_m;
}

/* Symmetric stress-slot helpers (defined so the SECONDMOMENT path can be
 * unfenced for arbitrary D later without rewriting the hot path). Layout
 * per the existing convention:
 *   1D NMOMENTS=3 : [m, p_x, T_xx]                                   -> NSTRESS=1
 *   2D NMOMENTS=6 : [m, p_x, p_y, T_xx, T_yy, T_xy]                  -> NSTRESS=3
 *   3D NMOMENTS=10: [m, p_x, p_y, p_z, T_xx, T_yy, T_zz, T_xy, T_xz, T_yz] -> NSTRESS=6
 * Diagonals occupy 1+NUMDIMS..1+2*NUMDIMS-1; off-diagonals (upper triangle
 * in lex order (a,b) with a<b) follow. cbe_T_idx returns the slot index
 * for symmetric T_{a,b}; cbe_basis_T_r/_w guard the same way the
 * momentum accessors do. SECONDMOMENT non-3D still fenced today; these
 * helpers exist so the call sites that use them are unfence-safe. */
#define CBE_NSTRESS (NUMDIMS * (NUMDIMS + 1) / 2)

/* Heat-flux (contracted third-moment) slot count and semantic slot-block
 * boundaries. The row is packed [m | p (NUMDIMS) | T (CBE_NSTRESS) | Q (CBE_NHEAT)].
 * CBE_NHEAT = NUMDIMS under CBE_INTEGRATOR_HEATFLUX, else 0.
 *
 * Blocks are half-open [begin, end):
 *   momentum : [1,               1+NUMDIMS)
 *   stress   : [CBE_STRESS_BEGIN, CBE_STRESS_END)
 *   heatflux : [CBE_HEAT_BEGIN,   CBE_HEAT_END)
 * With HEATFLUX off, CBE_NHEAT==0 and CBE_STRESS_END == CBE_INTEGRATOR_NMOMENTS,
 * so every stress-block loop is bitwise unchanged. NEVER end a stress-only loop
 * at CBE_INTEGRATOR_NMOMENTS -- use CBE_STRESS_END, or it silently absorbs Q. */
#if defined(CBE_INTEGRATOR_HEATFLUX)
#define CBE_NHEAT NUMDIMS
#else
#define CBE_NHEAT 0
#endif
#define CBE_STRESS_BEGIN (1 + NUMDIMS)
#define CBE_STRESS_END   (1 + NUMDIMS + CBE_NSTRESS)
#define CBE_HEAT_BEGIN   (CBE_STRESS_END)
#define CBE_HEAT_END     (CBE_STRESS_END + CBE_NHEAT)

/* Heat-flux slot accessors, mirroring the momentum accessors. Q_k is the
 * EXTENSIVE relative-frame contracted third moment m*<w_k |w|^2> (w = v - V_cell).
 * Reads 0 / drops the write when HEATFLUX is off or k >= NUMDIMS, so callers
 * are dimension- and flag-agnostic. */
#if defined(CBE_INTEGRATOR_HEATFLUX)
/* Only defined under HEATFLUX: with the flag off CBE_HEAT_BEGIN == NMOMENTS, so
 * a raw row[cbe_q_idx(k)] would be one past the last slot. Fencing it makes any
 * flag-off use a loud compile error instead of a silent out-of-bounds access
 * (use the guarded cbe_basis_q_r/_w/_a accessors for flag-agnostic code). */
KOKKOS_INLINE_FUNCTION int cbe_q_idx(int k) { return CBE_HEAT_BEGIN + k; }
#endif
KOKKOS_INLINE_FUNCTION double cbe_basis_q_r(const double *row, int k) {
#if defined(CBE_INTEGRATOR_HEATFLUX)
    return (k < NUMDIMS) ? row[CBE_HEAT_BEGIN + k] : 0.0;
#else
    (void)row; (void)k; return 0.0;
#endif
}
KOKKOS_INLINE_FUNCTION void cbe_basis_q_w(double *row, int k, double val) {
#if defined(CBE_INTEGRATOR_HEATFLUX)
    if(k < NUMDIMS) row[CBE_HEAT_BEGIN + k] = val;
#else
    (void)row; (void)k; (void)val;
#endif
}
KOKKOS_INLINE_FUNCTION void cbe_basis_q_a(double *row, int k, double val) {
#if defined(CBE_INTEGRATOR_HEATFLUX)
    if(k < NUMDIMS) row[CBE_HEAT_BEGIN + k] += val;
#else
    (void)row; (void)k; (void)val;
#endif
}
KOKKOS_INLINE_FUNCTION void cbe_basis_q_load_3(const double *row, double q3[3]) {
    q3[0] = cbe_basis_q_r(row, 0);
    q3[1] = cbe_basis_q_r(row, 1);
    q3[2] = cbe_basis_q_r(row, 2);
}
KOKKOS_INLINE_FUNCTION void cbe_basis_q_store_3(double *row, const double q3[3]) {
    cbe_basis_q_w(row, 0, q3[0]);
    cbe_basis_q_w(row, 1, q3[1]);
    cbe_basis_q_w(row, 2, q3[2]);
}

KOKKOS_INLINE_FUNCTION int cbe_T_idx(int a, int b) {
    if(a > b) { int tmp = a; a = b; b = tmp; }
    if(a == b) return 1 + NUMDIMS + a;
    const int off = a * (2 * NUMDIMS - a - 1) / 2 + (b - a - 1);
    return 1 + 2 * NUMDIMS + off;
}
KOKKOS_INLINE_FUNCTION double cbe_basis_T_r(const double *row, int a, int b) {
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
    return row[cbe_T_idx(a, b)];
#else
    (void)row; (void)a; (void)b;
    return 0.0;
#endif
}
KOKKOS_INLINE_FUNCTION void cbe_basis_T_w(double *row, int a, int b, double val) {
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
    row[cbe_T_idx(a, b)] = val;
#else
    (void)row; (void)a; (void)b; (void)val;
#endif
}

/* Active-dimensional symmetric stress workspace helpers.
 *
 * Stress math operates on a 3x3 workspace tensor for shape uniformity (matches
 * the 3-vector convention for dp[3]/Vel[3]/Face_Area_Vec[3]), but ONLY the
 * upper-left NUMDIMS x NUMDIMS block carries meaningful values. Off-block
 * entries are kept at exactly zero so that downstream consumers (Jacobi PSD
 * projection, principal-minors realizability test, n.S.n contractions) reduce
 * to the correct active-dim physics without per-D special-casing in callers.
 *
 * These helpers carry the dim-aware layout to all stress consumers so the
 * SECONDMOMENT non-3D fence at declarations/precompiler_logic.h can be lifted.
 *
 * Semantics:
 *   _load_active(row, T)  -- zero T[3][3], then fill the active D x D upper
 *                            triangle (symmetrized) from row[T_idx(a,b)].
 *   _load_active_scaled(row, scale, T)  -- same but pre-multiplied by `scale`
 *                            (useful for R = T/m).
 *   _store_active(row, T) -- write T_ab for active (a<=b)<NUMDIMS back into
 *                            row[T_idx(a,b)]. Inactive entries ignored.
 *   _trace_active(row, scale) -- sum_{a<NUMDIMS} row[T_idx(a,a)] * scale.
 *
 * Realizability + PSD projection helpers operate on the same 3x3 workspace
 * but ignore inactive rows/cols, so e.g. in 1D the Jacobi sweep is a no-op
 * and only S[0][0] participates in the eigenvalue floor / clamp. */
KOKKOS_INLINE_FUNCTION void cbe_basis_T_load_active(
    const double *row, double T[3][3])
{
    for(int a=0; a<3; a++) for(int b=0; b<3; b++) T[a][b] = 0.0;
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
    for(int a=0; a<NUMDIMS; a++) {
        T[a][a] = row[cbe_T_idx(a, a)];
        for(int b=a+1; b<NUMDIMS; b++) {
            const double Tab = row[cbe_T_idx(a, b)];
            T[a][b] = Tab; T[b][a] = Tab;
        }
    }
#else
    (void)row;
#endif
}
KOKKOS_INLINE_FUNCTION void cbe_basis_T_load_active_scaled(
    const double *row, double scale, double T[3][3])
{
    cbe_basis_T_load_active(row, T);
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
    for(int a=0; a<NUMDIMS; a++) {
        T[a][a] *= scale;
        for(int b=a+1; b<NUMDIMS; b++) { T[a][b] *= scale; T[b][a] = T[a][b]; }
    }
#else
    (void)scale;
#endif
}
KOKKOS_INLINE_FUNCTION void cbe_basis_T_store_active(
    double *row, const double T[3][3])
{
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
    for(int a=0; a<NUMDIMS; a++) {
        row[cbe_T_idx(a, a)] = T[a][a];
        for(int b=a+1; b<NUMDIMS; b++) row[cbe_T_idx(a, b)] = T[a][b];
    }
#else
    (void)row; (void)T;
#endif
}
KOKKOS_INLINE_FUNCTION double cbe_basis_T_trace_active(
    const double *row, double scale)
{
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
    double tr = 0.0;
    for(int a=0; a<NUMDIMS; a++) tr += row[cbe_T_idx(a, a)];
    return tr * scale;
#else
    (void)row; (void)scale;
    return 0.0;
#endif
}

/* ===== Primitive (ρ, v, S) row helpers — primitive-gradient swap support =====
 *
 * The primitive-gradient swap will make the gradient writer and face
 * reconstruction operate on primitive rows (ρ, v_k, S_kl) rather than moment
 * rows (m, p_k, T_kl). These helpers convert between the two packings; the
 * slot layout of the primitive row matches the existing moment-row packing
 * exactly, slot-for-slot:
 *   slot 0           : ρ (= m)
 *   slots 1..NUMDIMS : v_k = p_k / ρ
 *   stress slots     : S_kl = T_kl / ρ - v_k v_l         (SECONDMOMENT only)
 * The stress slots are indexed by cbe_T_idx() exactly as in the moment row.
 *
 * Identity (load-bearing for the swap):
 *     ρ · T_kl − p_k p_l ≡ ρ² · S_kl
 * Moment-cone realizability (m·T − p·p ⪰ 0) is therefore exactly equivalent
 * to primitive realizability (ρ ≥ ρ_floor, S ⪰ 0). The face limiter exploits
 * this.
 *
 * The persistent storage field is still spelled Gradients_CBE_basis_moments
 * but holds primitive-gradient slots after the swap. The field-name rename
 * is out of scope; see the particle_data.h doc.
 *
 * These helpers are defined but not yet used: no gradient writer / face
 * reader / limiter behavior change from their presence. */

/* Single SSOT for "is this row's density active enough to divide by?".
 * Used at every primitive-derivation site (primitive conversion, scratch-row
 * gradient gating, face-clamp consistency check). Matches the existing
 * MIN_REAL_NUMBER threshold used by cbe_clamp_face_Q and the pair-matching
 * cost helpers (cbe_cost_v_only, cbe_cost_trace_w2). Do NOT introduce a
 * second density floor — grep this name to find every site that gates on
 * "active enough to divide". */
KOKKOS_INLINE_FUNCTION
double cbe_rho_active_floor(void) { return MIN_REAL_NUMBER; }

/* Moment row -> primitive row. Both arrays sized [CBE_INTEGRATOR_NMOMENTS]
 * with the slot packing described above. Scratch rows (Q_row[0] below the
 * active-density floor) get prim_row[0] = Q_row[0] (the raw density, preserved
 * for downstream gating) and all v / S slots set to zero — the caller MUST
 * NOT consume those slots without first re-checking the floor. The primitive
 * conversion never divides by a sub-floor density; the explicit zeros prevent
 * NaN/Inf from leaking into downstream consumers.
 *
 * Inactive dimensions (k >= NUMDIMS) are not packed into the row at all
 * (NMOMENTS shrinks in low-D, matching the moment-row convention). The loop
 * bounds use NUMDIMS so the compiler folds away the inactive iterations. */
KOKKOS_INLINE_FUNCTION
void cbe_moments_to_primitives_row(const double Q_row[CBE_INTEGRATOR_NMOMENTS],
                                   double prim_row[CBE_INTEGRATOR_NMOMENTS])
{
    const double rho = Q_row[0];
    prim_row[0] = rho;
    /* Strict `>` matches the existing active-row predicate used by
     * cbe_clamp_face_Q (Q_face[m][0] <= MIN_REAL_NUMBER -> inactive/clamped).
     * SSOT consistency: same edge convention everywhere. */
    const bool active = (rho > cbe_rho_active_floor());
    const double inv_rho = active ? (1.0 / rho) : 0.0;

    double v_tmp[3] = {0.0, 0.0, 0.0};
    for(int k=0; k<NUMDIMS; k++) {
        const double v_k = cbe_basis_p_r(Q_row, k) * inv_rho;
        v_tmp[k] = v_k;
        cbe_basis_p_w(prim_row, k, active ? v_k : 0.0);
    }

#if defined(CBE_INTEGRATOR_SECONDMOMENT)
    for(int a=0; a<NUMDIMS; a++) {
        const double T_aa = cbe_basis_T_r(Q_row, a, a);
        const double S_aa = active ? (T_aa * inv_rho - v_tmp[a] * v_tmp[a]) : 0.0;
        cbe_basis_T_w(prim_row, a, a, S_aa);
        for(int b=a+1; b<NUMDIMS; b++) {
            const double T_ab = cbe_basis_T_r(Q_row, a, b);
            const double S_ab = active ? (T_ab * inv_rho - v_tmp[a] * v_tmp[b]) : 0.0;
            cbe_basis_T_w(prim_row, a, b, S_ab);
        }
    }
#endif
#if defined(CBE_INTEGRATOR_HEATFLUX)
    /* Specific central heat flux q~_k = <w'_k |w'|^2> (w' = v - V_cell - u),
     *   q~_k = Q_k/m - 2 S_kj u_j - u_k (trS + |u|^2),   u = v_tmp (basis mean). */
    {
        double S_mat[3][3]; cbe_basis_T_load_active(prim_row, S_mat);
        double trS = 0.0, u2 = 0.0;
        for(int a=0; a<NUMDIMS; a++) { trS += S_mat[a][a]; u2 += v_tmp[a]*v_tmp[a]; }
        for(int k=0; k<NUMDIMS; k++) {
            double Suj = 0.0;
            for(int j=0; j<NUMDIMS; j++) Suj += S_mat[k][j] * v_tmp[j];
            const double q_k = cbe_basis_q_r(Q_row, k) * inv_rho
                             - 2.0 * Suj - v_tmp[k] * (trS + u2);
            cbe_basis_q_w(prim_row, k, active ? q_k : 0.0);
        }
    }
#endif
}

/* Primitive row -> moment row. Deterministic, no iteration. The inverse of
 * cbe_moments_to_primitives_row at every site where the primitive row was
 * built from a row with ρ > cbe_rho_active_floor(). At or below the floor
 * the caller must NOT use this helper — for sub-floor rows the face
 * reconstruction stays first-order moment, bypassing the round-trip.
 *
 * Identity: applying primitives_to_moments after moments_to_primitives is
 * algebraically exact for any row with ρ > floor. FP cancellation can still
 * occur in the forward step (S = T/ρ − vv for cold or warm-small S); the
 * inverse step just multiplies by ρ and adds vv back, so the round-trip
 * recovers the original moment row only up to the cancellation error in S. */
KOKKOS_INLINE_FUNCTION
void cbe_primitives_to_moments_row(const double prim_row[CBE_INTEGRATOR_NMOMENTS],
                                   double Q_row[CBE_INTEGRATOR_NMOMENTS])
{
    const double rho = prim_row[0];
    Q_row[0] = rho;

    double v_tmp[3] = {0.0, 0.0, 0.0};
    for(int k=0; k<NUMDIMS; k++) {
        const double v_k = cbe_basis_p_r(prim_row, k);
        v_tmp[k] = v_k;
        cbe_basis_p_w(Q_row, k, rho * v_k);
    }

#if defined(CBE_INTEGRATOR_SECONDMOMENT)
    for(int a=0; a<NUMDIMS; a++) {
        const double S_aa = cbe_basis_T_r(prim_row, a, a);
        cbe_basis_T_w(Q_row, a, a, rho * (S_aa + v_tmp[a] * v_tmp[a]));
        for(int b=a+1; b<NUMDIMS; b++) {
            const double S_ab = cbe_basis_T_r(prim_row, a, b);
            cbe_basis_T_w(Q_row, a, b, rho * (S_ab + v_tmp[a] * v_tmp[b]));
        }
    }
#endif
#if defined(CBE_INTEGRATOR_HEATFLUX)
    /* Inverse of the q~ primitive: Q_k = m (q~_k + 2 S_kj u_j + u_k (trS + |u|^2)). */
    {
        double S_mat[3][3]; cbe_basis_T_load_active(prim_row, S_mat);
        double trS = 0.0, u2 = 0.0;
        for(int a=0; a<NUMDIMS; a++) { trS += S_mat[a][a]; u2 += v_tmp[a]*v_tmp[a]; }
        for(int k=0; k<NUMDIMS; k++) {
            double Suj = 0.0;
            for(int j=0; j<NUMDIMS; j++) Suj += S_mat[k][j] * v_tmp[j];
            const double q_tilde = cbe_basis_q_r(prim_row, k);
            cbe_basis_q_w(Q_row, k, rho * (q_tilde + 2.0 * Suj + v_tmp[k] * (trS + u2)));
        }
    }
#endif
}

/* SSOT relative <-> absolute moment transforms (finite
 * absolute-update round-trip in cbe_drift_kick).
 *
 * SIGN CONVENTION (origin shift delta): the stored row is RELATIVE to the cell
 * bulk velocity V (w = v - V). cbe_relative_row_to_absolute maps stored ->
 * absolute-about-origin with delta = +V; cbe_absolute_to_relative_row is the
 * exact inverse (delta = -V applied to the absolute moments). All outputs are
 * RAW moments (m, p, T, and Q the raw contracted third moment), NOT central /
 * specific primitives -- the raw moments are what transform by the binomial
 * origin shift below.
 *
 *   ABSOLUTE-frame moments of basis b (delta = V):
 *     m_abs    = m_b
 *     p_abs[a] = m_b * <v_a>_b           = p_rel[a] + m_b * V[a]
 *     T_abs[a,b] = m_b * <v_a v_b>_b     = T_rel[a,b] + V[a] p_rel[b] + p_rel[a] V[b] + m_b V[a] V[b]
 *     Q_abs[k] = m_b * <v_k |v|^2>_b     = Q_rel[k] + 2 T_rel[k,j] V[j] + V[k] trT_rel
 *                                          + |V|^2 p_rel[k] + 2 V[k] (V.p_rel) + m_b V[k] |V|^2
 *       (Q slots present only under CBE_INTEGRATOR_HEATFLUX; Q_abs_out is zeroed
 *        otherwise. Q_abs_out[3] / Q_abs_in[3] are the extra transform arguments.)
 *
 *   RELATIVE-frame storage matches the inverse (delta = -V on the absolute inputs):
 *     p_rel[a]   = p_abs[a]   - m_b * V[a]
 *     T_rel[a,b] = T_abs[a,b] - V[a] p_rel[b] - p_rel[a] V[b] - m_b V[a] V[b]   (uses new p_rel)
 *     Q_rel[k]   = Q_abs[k] - 2 T_abs[k,j] V[j] - V[k] trT_abs
 *                           + |V|^2 p_abs[k] + 2 V[k] (V.p_abs) - m_b V[k] |V|^2
 *       (odd-in-V terms flip sign vs the forward map; even-in-V terms keep sign.)
 *
 * These two helpers are the SSOT used by the cbe_drift_kick absolute
 * round-trip and by the standalone test test/cbe_frame_transform (unit-checked
 * against an independent brute-force sample oracle). The row layout is the same
 * in both frames; only the [1..NUMDIMS], [T_idx], and [q_idx] slot VALUES
 * differ. Operations are NUMDIMS-aware and gate the stress/Q blocks on
 * SECONDMOMENT / HEATFLUX. */
KOKKOS_INLINE_FUNCTION
void cbe_relative_row_to_absolute(
    const double row_rel[CBE_INTEGRATOR_NMOMENTS],
    const double V[3],
    double *m_abs_out,
    double p_abs_out[3],
    double T_abs_out[3][3],
    double Q_abs_out[3])
{
    const double m_b = row_rel[0];
    *m_abs_out = m_b;
    /* Read RELATIVE momentum slots; populate the active dims of p_abs. */
    double p_rel_a[3] = {0,0,0};
    for(int a=0;a<NUMDIMS;a++) p_rel_a[a] = cbe_basis_p_r(row_rel, a);
    for(int a=0;a<3;a++) p_abs_out[a] = 0.0;
    for(int a=0;a<NUMDIMS;a++) p_abs_out[a] = p_rel_a[a] + m_b * V[a];
    /* T_abs = T_rel + V*p_rel + p_rel*V + m*V*V on active block; zero outside. */
    for(int a=0;a<3;a++) for(int b=0;b<3;b++) T_abs_out[a][b] = 0.0;
    for(int a=0;a<3;a++) Q_abs_out[a] = 0.0;
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
    for(int a=0;a<NUMDIMS;a++) {
        T_abs_out[a][a] = cbe_basis_T_r(row_rel, a, a)
                        + 2.0 * V[a] * p_rel_a[a]
                        + m_b * V[a] * V[a];
        for(int b=a+1;b<NUMDIMS;b++) {
            const double T_ab = cbe_basis_T_r(row_rel, a, b)
                              + V[a] * p_rel_a[b] + V[b] * p_rel_a[a]
                              + m_b * V[a] * V[b];
            T_abs_out[a][b] = T_ab; T_abs_out[b][a] = T_ab;
        }
    }
#endif
#if defined(CBE_INTEGRATOR_HEATFLUX)
    /* Q_abs (raw contracted third moment about origin) from RELATIVE inputs by
     * the origin-shift delta = V (H_i = <v_i |v|^2 f>; see design notation):
     *   Q'_k = Q_k + 2 T_kj V_j + V_k trT + |V|^2 p_k + 2 V_k (V.p) + m V_k |V|^2   */
    {
        double T_rel_mat[3][3]; cbe_basis_T_load_active(row_rel, T_rel_mat);
        double trT = 0.0, V2 = 0.0, Vp = 0.0;
        for(int a=0;a<NUMDIMS;a++) { trT += T_rel_mat[a][a]; V2 += V[a]*V[a]; Vp += V[a]*p_rel_a[a]; }
        for(int a=0;a<NUMDIMS;a++) {
            double TdotV = 0.0;
            for(int j=0;j<NUMDIMS;j++) TdotV += T_rel_mat[a][j] * V[j];
            Q_abs_out[a] = cbe_basis_q_r(row_rel, a)
                         + 2.0 * TdotV + V[a] * trT + V2 * p_rel_a[a]
                         + 2.0 * V[a] * Vp + m_b * V[a] * V2;
        }
    }
#endif
}

KOKKOS_INLINE_FUNCTION
void cbe_absolute_to_relative_row(
    double m_abs,
    const double p_abs_in[3],
    const double T_abs_in[3][3],
    const double Q_abs_in[3],
    const double V[3],
    double row_rel_out[CBE_INTEGRATOR_NMOMENTS])
{
    row_rel_out[0] = m_abs;
    /* Compute NEW p_rel first; T_rel update uses NEW p_rel below. */
    double p_rel_new_a[3] = {0,0,0};
    for(int a=0;a<NUMDIMS;a++) {
        p_rel_new_a[a] = p_abs_in[a] - m_abs * V[a];
        cbe_basis_p_w(row_rel_out, a, p_rel_new_a[a]);
    }
#if defined(CBE_INTEGRATOR_SECONDMOMENT)
    for(int a=0;a<NUMDIMS;a++) {
        const double T_rel_aa = T_abs_in[a][a]
                              - 2.0 * V[a] * p_rel_new_a[a]
                              - m_abs * V[a] * V[a];
        cbe_basis_T_w(row_rel_out, a, a, T_rel_aa);
        for(int b=a+1;b<NUMDIMS;b++) {
            const double T_rel_ab = T_abs_in[a][b]
                                  - V[a] * p_rel_new_a[b] - V[b] * p_rel_new_a[a]
                                  - m_abs * V[a] * V[b];
            cbe_basis_T_w(row_rel_out, a, b, T_rel_ab);
        }
    }
#else
    (void)T_abs_in;
#endif
#if defined(CBE_INTEGRATOR_HEATFLUX)
    /* Inverse origin-shift (delta = -V) applied to the ABSOLUTE moments:
     *   Q_k = Q'_k - 2 T'_kj V_j - V_k trT' + |V|^2 p'_k + 2 V_k (V.p') - m V_k |V|^2
     * Guaranteed inverse of cbe_relative_row_to_absolute (translation group). */
    {
        double trT = 0.0, V2 = 0.0, Vp = 0.0;
        for(int a=0;a<NUMDIMS;a++) { trT += T_abs_in[a][a]; V2 += V[a]*V[a]; Vp += V[a]*p_abs_in[a]; }
        for(int a=0;a<NUMDIMS;a++) {
            double TdotV = 0.0;
            for(int j=0;j<NUMDIMS;j++) TdotV += T_abs_in[a][j] * V[j];
            const double q_rel = Q_abs_in[a]
                               - 2.0 * TdotV - V[a] * trT + V2 * p_abs_in[a]
                               + 2.0 * V[a] * Vp - m_abs * V[a] * V2;
            cbe_basis_q_w(row_rel_out, a, q_rel);
        }
    }
#else
    (void)Q_abs_in;
#endif
}

#endif  /* CBE_INTEGRATOR */
#endif  /* CBE_MOMENT_ALGEBRA_H */
