/* Standalone unit test for the CBE relative<->absolute moment frame transforms
 * and the moment<->primitive conversion (src/sidm/cbe_moment_algebra.h), for the
 * CBE_INTEGRATOR_HEATFLUX (13-moment) extension.
 *
 * Validated against a BRUTE-FORCE particle-sample oracle: a small set of
 * weighted velocity samples has its relative-frame (about V) and absolute-frame
 * raw moments (m, p, T, Q) computed DIRECTLY from the samples, then the real
 * transform is required to map one to the other. This independently pins the
 * sign/cross-term algebra -- a matched-sign error survives a pure rel->abs->rel
 * roundtrip but fails the oracle. Roundtrip identity + primitive roundtrip are
 * also checked. Test cases carry nonzero boost, nonzero mean momentum,
 * off-diagonal stress, nonzero Q, and asymmetric samples.
 *
 * Compiled once per dimension (NUMDIMS + CBE_INTEGRATOR_NMOMENTS via -D); see
 * run_test.sh. Pure host C++; no GIZMO globals, no Kokkos, no HDF5.
 */
#include <cstdio>
#include <cmath>
#include <vector>

/* ---- includer contract that GIZMO normally supplies via allvars.h ----
 * NUMDIMS and CBE_INTEGRATOR_NMOMENTS are supplied on the compile line by
 * run_test.sh (one build per dimension); the code below uses them directly so
 * a build without them fails to compile. */
#define CBE_INTEGRATOR
#define CBE_INTEGRATOR_SECONDMOMENT
#define CBE_INTEGRATOR_HEATFLUX
#define MIN_REAL_NUMBER 1.0e-37

#include "../../src/sidm/cbe_moment_algebra.h"

static int g_fail = 0;
static const double TOL = 1e-12;

static void check(const char *what, double got, double want, double scale) {
    const double denom = (fabs(want) > scale) ? fabs(want) : scale;
    const double rel = fabs(got - want) / (denom > 0 ? denom : 1.0);
    if(rel > TOL || !std::isfinite(got)) {
        printf("    FAIL %-26s got=% .16e want=% .16e rel=%.3e\n", what, got, want, rel);
        g_fail++;
    }
}

/* One weighted velocity sample. */
struct Sample { double m; double v[3]; };

/* Direct (oracle) raw moments of a sample set about a chosen center `c`. */
static void oracle_moments(const std::vector<Sample>& s, const double c[3],
                           double& m, double p[3], double T[3][3], double Q[3]) {
    m = 0; for(int a=0;a<3;a++){ p[a]=0; Q[a]=0; for(int b=0;b<3;b++) T[a][b]=0; }
    for(const auto& q : s) {
        m += q.m;
        double w[3]; double w2 = 0;
        for(int a=0;a<NUMDIMS;a++){ w[a] = q.v[a]-c[a]; w2 += w[a]*w[a]; }
        for(int a=0;a<NUMDIMS;a++){
            p[a] += q.m * w[a];
            Q[a] += q.m * w[a] * w2;
            for(int b=0;b<NUMDIMS;b++) T[a][b] += q.m * w[a]*w[b];
        }
    }
}

static void run_case(const char* name, const std::vector<Sample>& s, const double V[3]) {
    printf("  case %s (NUMDIMS=%d NMOMENTS=%d)\n", name, NUMDIMS, CBE_INTEGRATOR_NMOMENTS);
    const double zero[3] = {0,0,0};

    /* Oracle: relative-about-V and absolute-about-0 moments. */
    double m_rel, p_rel[3], T_rel[3][3], Q_rel[3];
    double m_abs, p_abs[3], T_abs[3][3], Q_abs[3];
    oracle_moments(s, V,   m_rel, p_rel, T_rel, Q_rel);
    oracle_moments(s, zero,m_abs, p_abs, T_abs, Q_abs);
    const double scale = (m_abs > 0 ? m_abs : 1.0);

    /* Pack the RELATIVE oracle moments into a storage row. */
    double row_rel[CBE_INTEGRATOR_NMOMENTS];
    row_rel[0] = m_rel;
    for(int k=0;k<NUMDIMS;k++) cbe_basis_p_w(row_rel, k, p_rel[k]);
    for(int a=0;a<NUMDIMS;a++){ cbe_basis_T_w(row_rel, a, a, T_rel[a][a]);
        for(int b=a+1;b<NUMDIMS;b++) cbe_basis_T_w(row_rel, a, b, T_rel[a][b]); }
    for(int k=0;k<NUMDIMS;k++) cbe_basis_q_w(row_rel, k, Q_rel[k]);

    /* (1) rel -> abs must reproduce the absolute oracle moments. */
    double m_t, p_t[3], T_t[3][3], Q_t[3];
    cbe_relative_row_to_absolute(row_rel, V, &m_t, p_t, T_t, Q_t);
    check("relabs m", m_t, m_abs, scale);
    for(int k=0;k<NUMDIMS;k++) check("relabs p", p_t[k], p_abs[k], scale);
    for(int a=0;a<NUMDIMS;a++) for(int b=0;b<NUMDIMS;b++) check("relabs T", T_t[a][b], T_abs[a][b], scale);
    for(int k=0;k<NUMDIMS;k++) check("relabs Q", Q_t[k], Q_abs[k], scale);

    /* (2) abs -> rel must reproduce the relative oracle moments (independent
     *     of the roundtrip -- fed the absolute oracle directly). */
    double row_back[CBE_INTEGRATOR_NMOMENTS];
    cbe_absolute_to_relative_row(m_abs, p_abs, T_abs, Q_abs, V, row_back);
    check("absrel m", row_back[0], m_rel, scale);
    for(int k=0;k<NUMDIMS;k++) check("absrel p", cbe_basis_p_r(row_back,k), p_rel[k], scale);
    for(int a=0;a<NUMDIMS;a++) for(int b=a;b<NUMDIMS;b++) check("absrel T", cbe_basis_T_r(row_back,a,b), T_rel[a][b], scale);
    for(int k=0;k<NUMDIMS;k++) check("absrel Q", cbe_basis_q_r(row_back,k), Q_rel[k], scale);

    /* (3) rel -> abs -> rel roundtrip identity. */
    double row_rt[CBE_INTEGRATOR_NMOMENTS];
    cbe_absolute_to_relative_row(m_t, p_t, T_t, Q_t, V, row_rt);
    for(int k=0;k<CBE_INTEGRATOR_NMOMENTS;k++) check("roundtrip row", row_rt[k], row_rel[k], scale);

    /* (4) moments -> primitives -> moments roundtrip identity. */
    double prim[CBE_INTEGRATOR_NMOMENTS], mom2[CBE_INTEGRATOR_NMOMENTS];
    cbe_moments_to_primitives_row(row_rel, prim);
    cbe_primitives_to_moments_row(prim, mom2);
    for(int k=0;k<CBE_INTEGRATOR_NMOMENTS;k++) check("prim roundtrip", mom2[k], row_rel[k], scale);
}

int main() {
    printf("== cbe_frame_transform_test NUMDIMS=%d ==\n", NUMDIMS);

    /* Asymmetric samples with nonzero mean, off-diagonal correlation, nonzero
     * boost. Values chosen so p, off-diagonal T, and Q are all nonzero. */
    const double V[3]  = {0.7, -1.3, 0.4};

    std::vector<Sample> a = {
        {1.0, { 2.0, -1.0,  0.5}},
        {2.5, {-0.5,  3.0, -2.0}},
        {0.3, { 4.0,  0.2,  1.7}},
        {1.8, {-3.0, -2.5,  0.9}},
        {0.9, { 1.1,  2.2, -3.3}},
    };
    run_case("asym5", a, V);

    /* Second case: larger boost, different asymmetry. */
    const double V2[3] = {-2.2, 0.9, -0.6};
    std::vector<Sample> b = {
        {0.5, { 5.0,  0.0,  0.0}},
        {1.0, { 0.0, -4.0,  0.0}},
        {1.5, { 0.0,  0.0,  6.0}},
        {2.0, { 1.5,  1.5,  1.5}},
    };
    run_case("axis4", b, V2);

    if(g_fail == 0) { printf("PASS (NUMDIMS=%d)\n", NUMDIMS); return 0; }
    printf("FAILED: %d check(s) (NUMDIMS=%d)\n", g_fail, NUMDIMS);
    return 1;
}
