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
#include <math.h> /* allvars.h supplies the C math library; the header calls isfinite() unqualified */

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

/* ---- face-shape algebra checks (cbe_tilt_a_from_shat +
 * cbe_shape_onesided_moments) ------------------------------------------------
 * Arm selected by CBE_INTEGRATOR_RP_GAUSSIAN exactly as in production.
 * Dimension-independent scalar math; runs in every build. */

#if !defined(CBE_INTEGRATOR_RP_GAUSSIAN)
/* Forward skew of the tilt family (analytic), for the inversion roundtrip. */
static double tilt_shat_of_a(double a) {
    const double var = 1.0/3.0 - a*a/9.0;
    const double mu3 = -2.0*a/15.0 + 2.0*a*a*a/27.0;
    return mu3 / (var * sqrt(var));
}
#endif

/* Shape PDF g(w') for the active arm (matches cbe_shape_onesided_moments).
 * The compact support test carries an FP tolerance and evaluates at clamped x:
 * quadrature nodes AT the support edge can land marginally outside [-1,1] from
 * rounding in (w-w0)/c, and a hard zero there silently drops the edge node. */
static double shape_pdf(double w, double rho, double u_out, double sigma_x, double shp) {
#if defined(CBE_INTEGRATOR_RP_GAUSSIAN)
    const double r = (shp > 0.0) ? shp : 1.0;
    const double c = 0.79788456080286535588, d = r - 1.0;
    const double s1 = 1.0 / sqrt((1.0 - c*c)*d*d + r), s2 = r * s1;
    const double mode = u_out - c * sigma_x * (s2 - s1);
    const double w_s = (w < mode) ? (sigma_x * s1) : (sigma_x * s2);
    const double z = (w - mode) / w_s;
    return rho * c / (sigma_x * (s1 + s2)) * exp(-0.5 * z * z);
#else
    const double a = shp;
    const double var_x = 1.0/3.0 - a*a/9.0;
    const double c = sigma_x / sqrt(var_x);
    const double w0 = u_out - c*a/3.0;
    double x = (w - w0) / c;
    if(fabs(x) > 1.0 + 1.0e-12) return 0.0;
    x = (x < -1.0) ? -1.0 : ((x > 1.0) ? 1.0 : x);
    return rho / c * 0.5 * (1.0 + a*x);
#endif
}

static void run_shape_checks() {
    printf("  shape algebra (%s arm)\n",
#if defined(CBE_INTEGRATOR_RP_GAUSSIAN)
        "split-normal");
#else
        "top-hat tilt");
#endif

#if defined(CBE_INTEGRATOR_RP_GAUSSIAN)
    check("splitnorm r(0)", cbe_splitnorm_r_from_shat(0.0), 1.0, 1.0);
    {
        const double smax = CBE_SHAT_MAX * (1.0 - 1.0e-9);
        double worst_rt = 0.0;
        for(int i = 0; i <= 200; i++) {
            const double s = -smax + 2.0*smax*i/200.0;
            const double rv = cbe_splitnorm_r_from_shat(s);
            const double rt = fabs(cbe_splitnorm_shat_from_r(rv) - s);
            if(rt > worst_rt) worst_rt = rt;
        }
        check("splitnorm roundtrip", worst_rt, 0.0, 1.0e2);
    }
#else
    /* (a) tilt inversion: exact zero, odd symmetry, |a|<=1, and forward
     * roundtrip shat(a(shat)) == shat over the full range incl. endpoints. */
    check("tilt a(0)", cbe_tilt_a_from_shat(0.0), 0.0, 1.0);
    const double smax = CBE_SHAT_MAX * (1.0 - 1.0e-9);
    double worst_rt = 0.0, worst_odd = 0.0;
    for(int i = 0; i <= 2000; i++) {
        const double s = -smax + 2.0*smax*i/2000.0;
        const double av = cbe_tilt_a_from_shat(s);
        if(fabs(av) > 1.0) { printf("    FAIL |a|>1 at s=%g\n", s); g_fail++; }
        const double rt = fabs(tilt_shat_of_a(av) - s);
        if(rt > worst_rt) worst_rt = rt;
        const double od = fabs(cbe_tilt_a_from_shat(-s) + av);
        if(od > worst_odd) worst_odd = od;
    }
    check("tilt roundtrip", worst_rt, 0.0, 1.0e2);   /* abs tol 1e-10 via TOL*scale */
    check("tilt oddness",   worst_odd, 0.0, 1.0e2);
    /* endpoint: |a| -> 1 at the representable bound */
    if(fabs(cbe_tilt_a_from_shat(smax)) < 0.999) {
        printf("    FAIL tilt endpoint |a(smax)|=%g < 0.999\n",
               fabs(cbe_tilt_a_from_shat(smax))); g_fail++;
    }
#endif

    /* (b) one-sided moments vs direct Simpson quadrature of the shape PDF,
     * over a grid of (u_out, shat) states incl. F0 / warm / receding faces. */
    const double rho = 1.7, sigma_x = 0.8, c_x = 1.7320508075688772 * sigma_x;
    double worst_q = 0.0;
    for(int is = -2; is <= 2; is++) {
        const double shat = 0.49 * CBE_SHAT_MAX * is;
#if defined(CBE_INTEGRATOR_RP_GAUSSIAN)
        const double shp = cbe_splitnorm_r_from_shat(shat);
        const double wlo0 = -24.0*sigma_x, whi0 = 24.0*sigma_x;
#else
        const double shp = cbe_tilt_a_from_shat(shat);
        const double var_x = 1.0/3.0 - shp*shp/9.0;
        const double cc = sigma_x / sqrt(var_x);
        const double wlo0 = -cc*shp/3.0 - cc, whi0 = -cc*shp/3.0 + cc;   /* about u_out=0 */
#endif
        for(int iu = -3; iu <= 3; iu++) {
            const double u_out = 0.7 * c_x * iu;
            double m_cf[5];
            cbe_shape_onesided_moments(rho, u_out, c_x, shp, m_cf);
            const double lo = ((u_out + wlo0) > 0.0) ? (u_out + wlo0) : 0.0;
            const double hi = u_out + whi0;
            for(int k = 0; k < 5; k++) {
                auto simpson = [&](double a, double b) {
                    if(!(b > a)) return 0.0;
                    const int NP = 4000; const double h = (b - a) / NP;
                    double acc = 0.0;
                    for(int n = 0; n <= NP; n++) {
                        const double w = a + h*n;
                        double wk = 1.0; for(int kk = 0; kk < k; kk++) wk *= w;
                        const double f = wk * shape_pdf(w, rho, u_out, sigma_x, shp);
                        acc += f * ((n == 0 || n == NP) ? 1.0 : ((n % 2) ? 4.0 : 2.0));
                    }
                    return acc * h / 3.0;
                };
                double m_q = 0.0;
#if defined(CBE_INTEGRATOR_RP_GAUSSIAN)
                {
                    const double rv = (shp > 0.0) ? shp : 1.0;
                    const double cc = 0.79788456080286535588, dd = rv - 1.0;
                    const double s1 = 1.0 / sqrt((1.0 - cc*cc)*dd*dd + rv), s2 = rv * s1;
                    const double mode = u_out - cc * sigma_x * (s2 - s1);
                    if(mode > lo && mode < hi) m_q = simpson(lo, mode) + simpson(mode, hi);
                    else m_q = simpson(lo, hi);
                }
#else
                m_q = simpson(lo, hi);
#endif
                double sc = rho; for(int kk = 0; kk < k; kk++) sc *= (fabs(u_out) + sigma_x);
                const double rel = fabs(m_cf[k] - m_q) / sc;
                if(rel > worst_q) worst_q = rel;
            }
        }
    }
    if(worst_q > 1.0e-8) { printf("    FAIL onesided vs quadrature rel=%.3e\n", worst_q); g_fail++; }
    else printf("    onesided vs quadrature: max rel = %.2e\n", worst_q);

    /* (c) symmetric consistency: at shp=0, m1/m2/m3 must reproduce the
     * production symmetric flux-scalar branch formulas (pins the m_k index
     * mapping used by the skew deltas: F_m = m1, pstress = (m2-u m1)/S,
     * gomega = (m3 - 2u m2 + u^2 m1)/S^2 - m1/S). */
    double worst_s = 0.0;
    for(int iu = -6; iu <= 6; iu++) {
        const double u_out = 0.35 * c_x * iu;
        double m0[5];
        cbe_shape_onesided_moments(rho, u_out, c_x, 0.0, m0);
        double Fm, ps, go;
#if defined(CBE_INTEGRATOR_RP_GAUSSIAN)
        const double xi = u_out / sigma_x;
        const double Phi = 0.5 * erfc(-xi / 1.4142135623730951);
        const double phi = exp(-0.5*xi*xi) / 2.5066282746310002;
        Fm = rho * (sigma_x * phi + u_out * Phi); ps = rho * Phi; go = rho * phi / sigma_x;
#else
        if(u_out >= c_x)       { Fm = rho * u_out; ps = rho; go = 0.0; }
        else if(u_out > -c_x)  { const double up = u_out/c_x, onep = 1.0+up, omu2 = 1.0-up*up;
                                 Fm = 0.25*rho*c_x*onep*onep;
                                 ps = 0.25*rho*(2.0-up)*onep*onep;
                                 go = 0.375*rho*omu2*omu2/c_x; }
        else                   { Fm = 0.0; ps = 0.0; go = 0.0; }
#endif
        const double S = sigma_x * sigma_x;
        const double d1 = fabs(m0[1] - Fm) / (rho * sigma_x);
        const double d2 = fabs((m0[2] - u_out*m0[1])/S - ps) / rho;
        const double d3 = fabs((m0[3] - 2.0*u_out*m0[2] + u_out*u_out*m0[1])/(S*S) - m0[1]/S - go)
                          / (rho / sigma_x);
        if(d1 > worst_s) worst_s = d1;
        if(d2 > worst_s) worst_s = d2;
        if(d3 > worst_s) worst_s = d3;
    }
    if(worst_s > 1.0e-12) { printf("    FAIL symmetric-branch consistency rel=%.3e\n", worst_s); g_fail++; }
    else printf("    symmetric-branch consistency: max rel = %.2e\n", worst_s);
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

    run_shape_checks();

    if(g_fail == 0) { printf("PASS (NUMDIMS=%d)\n", NUMDIMS); return 0; }
    printf("FAILED: %d check(s) (NUMDIMS=%d)\n", g_fail, NUMDIMS);
    return 1;
}
