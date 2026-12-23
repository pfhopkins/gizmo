/* Standalone unit test of the kernel functions in src/mesh/kernel.h, for the KERNEL_FUNCTION and NUMDIMS given on the
   compile line (test_kernel_unit.py builds every KERNEL_FUNCTION 1-9 in 1, 2 and 3 dimensions). With h = 1, u = r/h:

   kernel_main, the hydro kernel W(u) (mode -1) and dW/du (mode +1):
     (n)  normalisation: the integral of W over the kernel volume is 1
     (d)  mode +1 is the derivative of mode -1
     (c)  W and dW are continuous at the internal joints of the piecewise kernels; W(1-) = 0, and dW(1-) = 0 except for
          the linear ramp (KERNEL_FUNCTION=1); W = dW = 0 for u >= 1; dW(0) = 0 where W is smooth at the centre (3-9)
     (p)  W >= 0 and dW <= 0 on [0,1); mode 0 returns modes -1 and +1 bit for bit; h scales out exactly
   kernel_gravity, the potential of a unit mass whose density is the 3D kernel: phi (mode -1), m1 (mode 1), m2 (mode 2),
   m0 (mode 0):
     (g1) m1 = (1/u) dphi/du      (g2) m2 = -(1/u) dm1/du      (g3) m0 = -(phi + u dphi/du), i.e. dphi/dh
     (g4) Poisson: 3 m1 + u dm1/du = 4 pi W (NUMDIMS=3 only, where kernel_main is the 3D kernel)
     (g5) Newtonian for u >= 1 (phi = -1/u, m1 = 1/u^3, m2 = 3/u^5, m0 = 0), and every mode continuous at u = 1
          (NUMDIMS=3 only, the only dimension with self-gravity)
     (g6) every mode continuous at the internal joints
     (g7) phi < 0, m1 > 0, m2 >= 0, m0 >= 0 (true for any non-negative density that does not increase outwards)

   Every tolerance is a bound of the rounding error of both sides, never a fixed number:
   - One evaluation of f (W, dW, phi, m1, m2, m0) by kernel.h errs by at most ROUNDOFF[f] * DBL_EPSILON * S_f, where
     S_f = max |f| over 0 < u < 1. ROUNDOFF is a first-order running error bound of kernel.h's own formulas (Higham,
     Accuracy and Stability of Numerical Algorithms, 2002, sec. 3.1: every operation and every decimal constant rounded,
     evaluated alongside the formulas with an error-carrying number type, maximised over 8192 points and NUMDIMS 1-3),
     doubled and rounded up. The large entries are cancellation in the expanded polynomials (the Wendland C6 potential
     sums terms of 1e5 to a result of order 1). They hold for IEEE double without contracted multiply-adds, which
     test_kernel_unit.py asks for (-ffp-contract=off).
   - Derivatives (d, g1-g4) use the 13-point central difference with step h = 2^-9 on dyadic points (all abscissae exact),
     kept inside one polynomial piece. It is exact for polynomials of degree <= 12; every piece of W and phi is a
     polynomial of degree <= 12 plus, outside the first joint, terms c/u^n, for which the truncation error
     (6!)^2/13! h^12 |f^(13)| is below 1e-16 at u >= 0.18. What remains is round-off, amplified by the sum of the
     stencil's weights over h: FD_COND / h = 1250.
   - Quadrature (n) is Gauss-Legendre with 10 nodes per polynomial piece, exact up to degree 19 (the highest here is 13:
     Wendland C6 times u^2), so its tolerance is again round-off only.
   A wrong coefficient or sign shows as an error of order 1e-3 to 1 in these metrics, nine orders of magnitude above
   the loosest bound. Pass/fail is the exit code; each row prints its largest error in units of its tolerance. */
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>

#define GIZMO_GPU_FUNCTION
#if !defined(NUMDIMS) || !defined(KERNEL_FUNCTION)
#error "compile with -DNUMDIMS=<1,2,3> -DKERNEL_FUNCTION=<1..9>"
#endif
#include "../../src/mesh/kernel.h"

enum {F_W, F_DW, F_PHI, F_M1, F_M2, F_M0, NF};
static const double ROUNDOFF_TABLE[10][NF] = { /* W, dW, phi, m1, m2, m0, in units of DBL_EPSILON * S_f (see above) */
    {0, 0, 0, 0, 0, 0},
    {4, 3, 4, 2, 5, 9},             /* 1 linear ramp */
    {6, 5, 11, 5, 6, 12},           /* 2 quadratic */
    {7, 9, 34, 40, 8, 120},         /* 3 cubic spline */
    {46, 79, 62, 45, 30, 36},       /* 4 quartic spline */
    {85, 181, 59, 107, 32, 164},    /* 5 quintic spline */
    {13, 13, 46, 43, 9, 15},        /* 6 Wendland C2 */
    {18, 23, 228, 274, 114, 22},    /* 7 Wendland C4 */
    {7, 8, 18, 20, 32, 14},         /* 8 two-part quadratic */
    {23, 29, 9420, 2360, 1176, 25}, /* 9 Wendland C6 */
};
static const double *ROUNDOFF = ROUNDOFF_TABLE[KERNEL_FUNCTION];
static const double EPS = DBL_EPSILON;

#if (KERNEL_FUNCTION == 3)
static const double JOINT[] = {0.5}; static const int NJOINT = 1;
#elif (KERNEL_FUNCTION == 4)
static const double JOINT[] = {0.2, 0.6}; static const int NJOINT = 2;
#elif (KERNEL_FUNCTION == 5)
static const double JOINT[] = {1./3., 2./3.}; static const int NJOINT = 2;
#elif (KERNEL_FUNCTION == 8)
static const double JOINT[] = {KERNEL_U0}; static const int NJOINT = 1;
#else
static const double JOINT[] = {1.}; static const int NJOINT = 0; /* a single polynomial on [0,1) */
#endif
static int piece(double u) {int p = 0; for(int j = 0; j < NJOINT; j++) {if(u >= JOINT[j]) {p++;}} return p;}

static double W(double u) {double wk = 0, dwk = 0; kernel_main(u, 1, 1, &wk, &dwk, -1); return wk;}
static double dW(double u) {double wk = 0, dwk = 0; kernel_main(u, 1, 1, &wk, &dwk, 1); return dwk;}
static double g(double u, int mode) {return kernel_gravity(u, 1, 1, mode);}
static double f(int q, double u)
{
    switch(q) {case F_W: return W(u); case F_DW: return dW(u); case F_PHI: return g(u, -1); case F_M1: return g(u, 1); case F_M2: return g(u, 2); default: return g(u, 0);}
}

/* 13-point central difference: f'(u) = sum_j c_j (f(u+jh) - f(u-jh)) / h, c_j = (-1)^(j+1) (6!)^2 / (j (6-j)! (6+j)!) */
static const int FD_M = 6;
static const double FD_C[FD_M + 1] = {0, 6./7., -15./56., 5./63., -1./56., 1./385., -1./5544.};
static const double FD_H = 1./512.;
static const double FD_COND = 2*(6./7. + 15./56. + 5./63. + 1./56. + 1./385. + 1./5544.);
static double fd(int q, double u) {double s = 0; for(int j = FD_M; j >= 1; j--) {s += FD_C[j] * (f(q, u + j*FD_H) - f(q, u - j*FD_H));} return s / FD_H;}
/* the stencil stays in one piece and below u = 1; on the first piece it may reach u < 0, where the piece's polynomial
   simply continues (kernel.h tests only u >= 1 and the joints) */
static bool fd_ok(double u) {return (u + FD_M*FD_H < 1) && (piece(u - FD_M*FD_H) == piece(u + FD_M*FD_H));}
/* bound of the error of fd(q, u): round-off of the 12 values (ROUNDOFF), of the 12-term sum and of the weights (8) */
static double S[NF], SLOPE[NF];
static double fd_err(int q) {return (FD_COND / FD_H) * (ROUNDOFF[q] + 8) * EPS * S[q];}

/* rows: each prints its largest error in units of its tolerance; a tolerance of 0 asks for exact equality */
struct Row {const char *name; int n; double worst, at;};
static Row rows[64]; static int nrows = 0;
static void check(const char *name, double err, double tol, double u)
{
    int i = 0; while(i < nrows && strcmp(rows[i].name, name)) {i++;}
    if(i == nrows) {rows[nrows++] = {name, 0, 0, 0};}
    double r = (!std::isfinite(err)) ? INFINITY : ((tol > 0) ? err / tol : (err > 0 ? INFINITY : 0));
    rows[i].n++; if(rows[i].n == 1 || r > rows[i].worst) {rows[i].worst = r; rows[i].at = u;}
}

/* Gauss-Legendre nodes and weights on [-1,1] (Newton on the Legendre recurrence, in long double) */
static const int NGL = 10;
static void gauss_legendre(double *x, double *w)
{
    for(int i = 0; i < NGL; i++)
    {
        long double z = cosl(M_PI * (i + 0.75L) / (NGL + 0.5L)), dp = 0;
        for(int it = 0; it < 100; it++)
        {
            long double p0 = 1, p1 = z;
            for(int k = 2; k <= NGL; k++) {long double p2 = ((2*k - 1) * z * p1 - (k - 1) * p0) / k; p0 = p1; p1 = p2;}
            dp = NGL * (z * p1 - p0) / (z*z - 1);
            long double dz = p1 / dp; z -= dz;
            if(fabsl(dz) < 1e-30L) {break;}
        }
        x[i] = (double)z; w[i] = (double)(2 / ((1 - z*z) * dp * dp));
    }
}

int main()
{
    const int NG = 1024; /* test points u = (k + 1/2) / NG: dyadic, so every stencil abscissa is exact */
    for(int k = 0; k < 8192; k++) {double u = (k + 0.5) / 8192; for(int q = 0; q < NF; q++) {S[q] = fmax(S[q], fabs(f(q, u)));}}
    /* slope scales, needed where a value one ulp below a joint or u = 1 is compared with the value at it: from u >= 1/16 (m2
       is singular at u = 0 for kernels 1 and 2), doubled for the joints that fall between grid points */
    for(int k = 0; k < NG; k++) {double u = (k + 0.5) / NG; if(u > 1./16. + FD_M*FD_H && fd_ok(u)) {for(int q = 0; q < NF; q++) {SLOPE[q] = fmax(SLOPE[q], 2*fabs(fd(q, u)));}}}
    printf("kernel_unit: KERNEL_FUNCTION=%d NUMDIMS=%d (KERNEL_NORM=%.17g)\n", KERNEL_FUNCTION, NUMDIMS, (double)KERNEL_NORM);

    /* (n) normalisation: S_d int_0^1 u^(d-1) W du = 1, S_d = 2, 2 pi, 4 pi. Bound: evaluation of W (ROUNDOFF), the rounded
       nodes (|d(u^(d-1) W)/du| integrates to at most 2 S_W) and weights, and the sum of 10 (NJOINT+1) positive terms */
    {
        double x[NGL], w[NGL]; gauss_legendre(x, w);
        const double Sd = (NUMDIMS == 1) ? 2 : ((NUMDIMS == 2) ? 2*M_PI : 4*M_PI);
        double edges[8] = {0}; int ne = 1; for(int j = 0; j < NJOINT; j++) {edges[ne++] = JOINT[j];} edges[ne++] = 1;
        double I = 0; int nq = 0;
        for(int p = 0; p + 1 < ne; p++)
        {
            double a = edges[p], b = edges[p + 1];
            for(int i = 0; i < NGL; i++) {double u = 0.5*(a + b) + 0.5*(b - a)*x[i]; I += 0.5*(b - a) * w[i] * Sd * pow(u, NUMDIMS - 1) * W(u); nq++;}
        }
        check("(n) normalisation: S_d int u^(d-1) W du = 1", fabs(I - 1), EPS * ((ROUNDOFF[F_W] + 2) * Sd * S[F_W] + nq + 2), 0);
    }

    for(int k = 0; k < NG; k++)
    {
        const double u = (k + 0.5) / NG;
        /* (p) signs, mode 0, exact scaling with h (powers of two scale exactly) */
        check("(p) W >= 0 on [0,1)", fmax(0., -W(u)), ROUNDOFF[F_W] * EPS * S[F_W], u);
        check("(p) dW <= 0 on [0,1)", fmax(0., dW(u)), ROUNDOFF[F_DW] * EPS * S[F_DW], u);
        double w0 = 0, dw0 = 0; kernel_main(u, 1, 1, &w0, &dw0, 0);
        check("(p) mode 0 = modes -1, +1 bit for bit", fabs(w0 - W(u)) + fabs(dw0 - dW(u)), 0, u);
        double hinv = 0, hinv3 = 0, hinv4 = 0; kernel_hinv(0.5, &hinv, &hinv3, &hinv4);
        double ws = 0, dws = 0; kernel_main(u, hinv3, hinv4, &ws, &dws, 0);
        check("(p) h = 1/2: W, dW scale by 2^d, 2^(d+1) exactly", fabs(ws - ldexp(W(u), NUMDIMS)) + fabs(dws - ldexp(dW(u), NUMDIMS + 1)), 0, u);
        check("(g7) phi < 0", (g(u, -1) < 0) ? 0 : INFINITY, 1, u);
        check("(g7) m1 > 0", (g(u, 1) > 0) ? 0 : INFINITY, 1, u);
        check("(g7) m2 >= 0", fmax(0., -g(u, 2)), ROUNDOFF[F_M2] * EPS * S[F_M2], u);
        check("(g7) m0 >= 0", fmax(0., -g(u, 0)), ROUNDOFF[F_M0] * EPS * S[F_M0], u);
        const int pw[4] = {1, 3, 5, 2}, md[4] = {-1, 1, 2, 0};
        for(int m = 0; m < 4; m++) {check("(g5) h = 1/2: modes scale by 2^(1,3,5,2) exactly", fabs(kernel_gravity(u, 2, 8, md[m]) - ldexp(g(u, md[m]), pw[m])), 0, u);}

        if(!fd_ok(u)) {continue;}
        /* (d) dW = W' */
        check("(d) dW = d/du W", fabs(dW(u) - fd(F_W, u)), ROUNDOFF[F_DW] * EPS * S[F_DW] + fd_err(F_W), u);
        /* (g1)-(g4); the last term of each bound is the rounding of the final combination */
        double phi = g(u, -1), m1 = g(u, 1), m2 = g(u, 2), m0 = g(u, 0), dphi = fd(F_PHI, u), dm1 = fd(F_M1, u);
        check("(g1) m1 = (1/u) dphi/du", fabs(m1 - dphi / u),
              ROUNDOFF[F_M1] * EPS * S[F_M1] + fd_err(F_PHI) / u + 2 * EPS * fabs(dphi / u), u);
        check("(g2) m2 = -(1/u) dm1/du", fabs(m2 + dm1 / u),
              ROUNDOFF[F_M2] * EPS * S[F_M2] + fd_err(F_M1) / u + 2 * EPS * fabs(dm1 / u), u);
        check("(g3) m0 = -(phi + u dphi/du)", fabs(m0 + (phi + u * dphi)),
              ROUNDOFF[F_M0] * EPS * S[F_M0] + ROUNDOFF[F_PHI] * EPS * S[F_PHI] + u * fd_err(F_PHI) + 4 * EPS * (fabs(phi) + fabs(u * dphi)), u);
#if (NUMDIMS == 3)
        check("(g4) Poisson: 3 m1 + u dm1/du = 4 pi W", fabs(3 * m1 + u * dm1 - 4 * M_PI * W(u)),
              3 * ROUNDOFF[F_M1] * EPS * S[F_M1] + u * fd_err(F_M1) + 4 * M_PI * (ROUNDOFF[F_W] + 2) * EPS * S[F_W] + 4 * EPS * (3 * fabs(m1) + fabs(u * dm1)), u);
#endif
    }

    /* (c), (g6) continuity at the internal joints: the value one ulp below against the value at the joint */
    for(int j = 0; j < NJOINT; j++)
    {
        double a = JOINT[j], lo = nextafter(a, 0.);
        for(int q = 0; q < NF; q++)
        {
            const char *nm = (q <= F_DW) ? "(c) W, dW continuous at the joints" : "(g6) phi, m1, m2, m0 continuous at the joints";
            check(nm, fabs(f(q, lo) - f(q, a)), 2 * ROUNDOFF[q] * EPS * S[q] + (a - lo) * SLOPE[q], a);
        }
    }
    /* (c) the edge u = 1 and compact support */
    {
        double u1 = nextafter(1., 0.);
        check("(c) W(1-) = 0", fabs(W(u1)), ROUNDOFF[F_W] * EPS * S[F_W] + (1 - u1) * S[F_DW], u1);
#if (KERNEL_FUNCTION != 1)
        check("(c) dW(1-) = 0", fabs(dW(u1)), ROUNDOFF[F_DW] * EPS * S[F_DW] + (1 - u1) * SLOPE[F_DW], u1);
#endif
#if (KERNEL_FUNCTION >= 3)
        check("(c) dW(0) = 0", fabs(dW(0)), ROUNDOFF[F_DW] * EPS * S[F_DW], 0);
#endif
        const double out[4] = {1, 1.5, 2, 1e3};
        for(int i = 0; i < 4; i++) {check("(c) W = dW = 0 for u >= 1", fabs(W(out[i])) + fabs(dW(out[i])), 0, out[i]);}
        /* (g5) Newtonian outside, and the limit from below */
        for(int i = 0; i < 4; i++)
        {
            double u = out[i];
            check("(g5) u >= 1: phi = -1/u", fabs(g(u, -1) + 1 / u), 4 * EPS / u, u);
            check("(g5) u >= 1: m1 = 1/u^3", fabs(g(u, 1) - 1 / (u*u*u)), 8 * EPS / (u*u*u), u);
            check("(g5) u >= 1: m2 = 3/u^5", fabs(g(u, 2) - 3 / (u*u*u*u*u)), 16 * EPS / (u*u*u*u*u), u);
            check("(g5) u >= 1: m0 = 0", fabs(g(u, 0)), 0, u);
        }
#if (NUMDIMS == 3)
        /* self-gravity is 3D only (BOX_SPATIAL_DIMENSION < 3 requires SELFGRAVITY_OFF). Kernel 8 scales its potential with
           KERNEL_NORM, which is the NUMDIMS-dimensional norm, so in 1D and 2D it does not meet the Newtonian value. */
        const double newton[4] = {-1, 1, 3, 0};
        for(int q = F_PHI; q <= F_M0; q++)
        {
            check("(g5) continuous at u = 1: phi, m1, m2, m0 -> -1, 1, 3, 0", fabs(f(q, u1) - newton[q - F_PHI]),
                  ROUNDOFF[q] * EPS * S[q] + (1 - u1) * SLOPE[q] + EPS * fabs(newton[q - F_PHI]), u1);
        }
#endif
    }
    /* kernel_hinv: hinv^d and hinv^(d+1), within the rounding of d and d+1 products */
    {
        double hinv = 0, hinv3 = 0, hinv4 = 0; kernel_hinv(0.3, &hinv, &hinv3, &hinv4);
        long double hi = 1 / 0.3L, h3 = powl(hi, NUMDIMS), h4 = h3 * hi;
        check("(p) kernel_hinv: hinv3 = hinv^d, hinv4 = hinv^(d+1)", fabsl(hinv3 - h3) / h3 + fabsl(hinv4 - h4) / h4, (2 * NUMDIMS + 3) * EPS, 0.3);
    }
    /* the macros: neighbour numbers ordered, core inside the kernel */
    check("(p) KERNEL_NMIN <= KERNEL_NDEF <= KERNEL_NMAX, 0 < KERNEL_CORE_SIZE < 1",
          (KERNEL_NMIN <= KERNEL_NDEF && KERNEL_NDEF <= KERNEL_NMAX && KERNEL_CORE_SIZE > 0 && KERNEL_CORE_SIZE < 1) ? 0 : INFINITY, 1, 0);

    int nfail = 0;
    for(int i = 0; i < nrows; i++)
    {
        bool ok = rows[i].worst <= 1;
        if(!ok) {nfail++;}
        printf("  %-4s %-62s %5d checks, worst error/tolerance %.2e at u = %.6g\n", ok ? "ok" : "FAIL", rows[i].name, rows[i].n, rows[i].worst, rows[i].at);
    }
    if(nfail) {printf("FAILED: %d of %d rows (KERNEL_FUNCTION=%d NUMDIMS=%d)\n", nfail, nrows, KERNEL_FUNCTION, NUMDIMS); return 1;}
    printf("PASS: %d rows (KERNEL_FUNCTION=%d NUMDIMS=%d)\n", nrows, KERNEL_FUNCTION, NUMDIMS);
    return 0;
}
