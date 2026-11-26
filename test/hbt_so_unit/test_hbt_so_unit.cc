/* Unit test (T-O1 to T-O4) for structure/hbt/hbt_so_core.h: mass inside a sphere from the tree against the direct count,
   with periodic images and with the particles split over several trees (as over MPI tasks), and the radius search
   against an analytic profile. Exit 0 only if every check passes. */
#define NUMDIMS 3
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <vector>
#include <algorithm>
#include "structure/hbt/hbt_so_core.h"

static int nfail = 0;
static void check(const char *name, bool ok, double val, double bar)
{
    printf("%s %s (%.6g, bar %.6g)\n", ok ? "PASS" : "FAIL", name, val, bar);
    if(!ok) {nfail++;}
}
static uint64_t rng_state = 20261126;
static double rnd() {rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17; return (double)(rng_state >> 11) / 9007199254740992.0;}

static double direct(const std::vector<double> &x, const std::vector<double> &m, const double *c, double R, double box)
{
    double s = 0;
    for(size_t i = 0; i < m.size(); i++)
    {
        double r2 = 0;
        for(int k = 0; k < 3; k++) {double d = x[3 * i + k] - c[k]; if(box > 0) {d = hbt_nearest(d, box);} r2 += d * d;}
        if(r2 <= R * R) {s += m[i];}
    }
    return s;
}

int main()
{
    /* clustered set in a box of 100: uniform background and three clumps, one across the box edge */
    const double box = 100; const long n = 60000;
    std::vector<double> x(3 * n), v(3 * n, 0.), m(n), h(n, 0.), u(n, 0.);
    const double cl[3][4] = {{30, 40, 50, 2.0}, {99.5, 0.5, 50, 1.0}, {70, 70, 5, 0.3}};
    for(long i = 0; i < n; i++)
    {
        m[i] = 0.5 + rnd();
        if(i % 2 == 0) {for(int k = 0; k < 3; k++) {x[3 * i + k] = box * rnd();}}
        else
        {
            const int c = (int)(i / 2 % 3); double r = cl[c][3] * pow(rnd(), 1.5) * 4, z = 2 * rnd() - 1, p = 2 * M_PI * rnd(), s = sqrt(1 - z * z); const double d[3] = {r * s * cos(p), r * s * sin(p), r * z};
            for(int k = 0; k < 3; k++) {double y = cl[c][k] + d[k]; y -= box * floor(y / box); if(y >= box) {y = 0;} x[3 * i + k] = y;}
        }
    }
    hbt_particles q; q.pos = x.data(); q.vel = v.data(); q.mass = m.data(); q.h = h.data(); q.utherm = u.data();
    std::vector<long> all(n); for(long i = 0; i < n; i++) {all[i] = i;}
    hbt_tree_storage T; T.build(q, 0., all.data(), n, 8);
    const hbt_tree_view tv = T.view();
    double mtot = 0; for(long i = 0; i < n; i++) {mtot += m[i];}

    /* T-O1: open box, random centres and radii, and centres on the clumps */
    double worst = 0; long ncase = 0, nonzero = 0;
    for(int t = 0; t < 400; t++)
    {
        double c[3]; const int cc = t % 4;
        for(int k = 0; k < 3; k++) {c[k] = (cc < 3) ? cl[cc][k] + 0.3 * (rnd() - 0.5) : box * rnd();}
        const double R = 0.05 * pow(600., rnd());   /* 0.05 .. 30 */
        const double a = hbt_so_mass_within(tv, c, R, 0.), b = direct(x, m, c, R, 0.);
        worst = std::max(worst, fabs(a - b) / std::max(b, 1e-300) * (b > 0 || a > 0)); ncase++; nonzero += (b > 0);
    }
    check("T-O1 open box: tree mass = direct count, 400 spheres, largest relative difference", worst <= 1e-12 && nonzero > 300, worst, 1e-12);
    {const double c[3] = {50, 50, 50}; check("T-O1 a sphere around everything holds the total mass", fabs(hbt_so_mass_within(tv, c, 200., 0.) / mtot - 1) <= 1e-12, hbt_so_mass_within(tv, c, 200., 0.) / mtot, 1);}
    {const double c[3] = {-500, 0, 0}; check("T-O1 a sphere far away holds nothing", hbt_so_mass_within(tv, c, 10., 0.) == 0, 0, 0);}

    /* T-O2: periodic box: spheres across faces, edges and corners */
    worst = 0; double gain = 0;
    for(int t = 0; t < 300; t++)
    {
        double c[3]; for(int k = 0; k < 3; k++) {c[k] = (rnd() < 0.6) ? ((rnd() < 0.5) ? 2 * rnd() : box - 2 * rnd()) : box * rnd();}
        if(t < 20) {c[0] = 99.5; c[1] = 0.5; c[2] = 50 + rnd();}
        const double R = 0.5 + 20 * rnd();
        const double a = hbt_so_mass_within(tv, c, R, box), b = direct(x, m, c, R, box), open = direct(x, m, c, R, 0.);
        worst = std::max(worst, fabs(a - b) / std::max(b, 1e-300)); gain = std::max(gain, b / std::max(open, 1e-300));
    }
    check("T-O2 periodic box: tree mass with images = direct count with nearest images, 300 spheres", worst <= 1e-12, worst, 1e-12);
    check("T-O2 control: without the images up to this factor of the mass is missed", gain > 1.5, gain, 1.5);

    /* T-O3: the particles split over 7 trees (as over tasks): the sum over the trees is the same mass */
    {
        std::vector<std::vector<long> > part(7); for(long i = 0; i < n; i++) {part[(size_t)(7 * rnd())].push_back(i);}
        std::vector<hbt_tree_storage> TT(7); for(int p = 0; p < 7; p++) {TT[p].build(q, 0., part[p].data(), (long)part[p].size(), 8);}
        worst = 0;
        for(int t = 0; t < 100; t++)
        {
            double c[3]; for(int k = 0; k < 3; k++) {c[k] = cl[t % 3][k] + rnd();}
            const double R = 0.2 + 10 * rnd(); double a = 0; for(int p = 0; p < 7; p++) {a += hbt_so_mass_within(TT[p].view(), c, R, box);}
            worst = std::max(worst, fabs(a - direct(x, m, c, R, box)) / direct(x, m, c, R, box));
        }
        check("T-O3 seven trees: summed mass = direct count", worst <= 1e-12, worst, 1e-12);
        hbt_tree_storage E; E.build(q, 0., all.data(), 0, 8); const double c[3] = {1, 2, 3};
        check("T-O3 an empty tree holds nothing", hbt_so_mass_within(E.view(), c, 5., box) == 0, 0, 0);
    }

    /* T-O4: radius search on an analytic profile M(<r) = M0 r / (r + a) (mean density falls monotonically): mean density = rho at the root of
       M0 / (r + a) = rho 4 pi / 3 r^2; from first guesses far too large, far too small and exact */
    {
        const double M0 = 10, a = 2, rho = 0.01, pi = M_PI;
        double lo = 0, hi = 100; for(int i = 0; i < 200; i++) {const double r = 0.5 * (lo + hi); if(M0 / (r + a) >= rho * 4 * pi / 3 * r * r) {lo = r;} else {hi = r;}}
        const double rtrue = lo; double worstr = 0, worstm = 0; int maxit = 0;
        const double guess[5] = {rtrue, 30 * rtrue, rtrue / 500, 1.01 * rtrue, 0.99 * rtrue};
        for(int g = 0; g < 5; g++)
        {
            hbt_so_state s = hbt_so_start(guess[g]);
            while(hbt_so_bracket_step(&s, M0 * s.r / (s.r + a), rho, 1e30)) {}
            worstr = std::max(worstr, fabs(s.lo / rtrue - 1)); worstm = std::max(worstm, fabs(s.mlo / (M0 * rtrue / (rtrue + a)) - 1)); maxit = std::max(maxit, s.iter);
        }
        check("T-O4 radius of the analytic profile from five first guesses, largest relative error", worstr <= 1e-9, worstr, 1e-9);
        check("T-O4 mass inside it, largest relative error", worstm <= 1e-9, worstm, 1e-9);
        check("T-O4 evaluations needed at most", maxit <= 80, maxit, 80);
        hbt_so_state s = hbt_so_start(1.0); while(hbt_so_bracket_step(&s, 1e-30, rho, 1e30)) {}
        check("T-O4 a profile below the threshold everywhere: radius 0, mass 0", s.lo == 0 && s.mlo == 0, s.lo, 0);
        s = hbt_so_start(1.0); while(hbt_so_bracket_step(&s, 1e30, rho, 50.)) {}
        check("T-O4 a profile above the threshold everywhere: stops at the largest radius allowed (50)", s.lo == 50., s.lo, 50);
    }
    printf("failures=%d\n", nfail);
    return nfail ? 1 : 0;
}
