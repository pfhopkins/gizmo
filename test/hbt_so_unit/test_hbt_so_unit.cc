/* Unit test (T-O1 to T-O5) for structure/hbt/hbt_so_core.h: mass inside a sphere from the tree against the direct count,
   with periodic images and with the particles split over several trees (as over MPI tasks), the radius search against an
   analytic profile and GADGET-4's zero rules, and the search against a transcription of GADGET-4's loop. Exit 0 only if
   every check passes. */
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

    /* T-O4: radius search (GADGET-4's bisection of [0, 3 r_guess]) on an analytic profile M(<r) = M0 r / (r + a) (mean density falls
       monotonically): mean density = rho at the root of M0 / (r + a) = rho 4 pi / 3 r^2; first brackets from 1.01 to 30 x the root */
    {
        const double M0 = 10, a = 2, rho = 0.01, pi = M_PI;
        double lo = 0, hi = 100; for(int i = 0; i < 200; i++) {const double r = 0.5 * (lo + hi); if(M0 / (r + a) >= rho * 4 * pi / 3 * r * r) {lo = r;} else {hi = r;}}
        const double rtrue = lo; double worstr = 0; int maxit = 0; bool mass_is_last = true, nonzero = true;
        const double rguess[5] = {rtrue / 2.9, rtrue, 10 * rtrue, 0.5 * rtrue, 0.4 * rtrue};
        for(int g = 0; g < 5; g++)
        {
            hbt_so_state s = hbt_so_start(rguess[g], 1e30);
            while(hbt_so_bisect_step(&s, M0 * s.r / (s.r + a), rho)) {}
            double m, r; hbt_so_result(&s, rho, 0., &m, &r);
            worstr = std::max(worstr, fabs(r / rtrue - 1)); maxit = std::max(maxit, s.iter); mass_is_last = mass_is_last && m == M0 * r / (r + a); nonzero = nonzero && m > 0;
        }
        check("T-O4 radius of the analytic profile from five first brackets, largest relative error (GADGET-4's stop at 1e-4)", worstr <= 1e-4 && nonzero, worstr, 1e-4);
        check("T-O4 mass = the profile at the radius returned", mass_is_last, mass_is_last, 1);
        check("T-O4 evaluations needed at most", maxit <= 60, maxit, 60);
        double m, r; hbt_so_state s = hbt_so_start(1.0, 1e30); while(hbt_so_bisect_step(&s, 1e30, rho)) {}
        hbt_so_result(&s, rho, 0., &m, &r);
        check("T-O4 above the threshold everywhere: the search ends at the bracket's right end and gives 0 (GADGET-4: density > 1.1 rho)", s.r > 2.99 && m == 0 && r == 0, s.r, 3);
        s = hbt_so_start(1.0, 1e30); while(hbt_so_bisect_step(&s, 1e-300 * s.r * s.r * s.r, rho)) {}
        hbt_so_result(&s, rho, 0., &m, &r);
        check("T-O4 below the threshold everywhere: the bracket shrinks to radius 0 (converged, not the step limit), result 0", s.phase == 2 && m == 0 && r == 0, s.r, 0);
        s = hbt_so_start(rtrue, 1e30); while(hbt_so_bisect_step(&s, M0 * s.r / (s.r + a), rho)) {}
        hbt_so_result(&s, rho, 1.01 * M0 * rtrue / (rtrue + a), &m, &r);
        check("T-O4 mass below the floor of 5 mean particle masses: 0", m == 0 && r == 0, m, 0);
        s = hbt_so_start(0., 1e30); hbt_so_result(&s, rho, 0., &m, &r);
        check("T-O4 no first bracket (a group without subhalo): 0 without any evaluation", m == 0 && r == 0 && hbt_so_bisect_step(&s, 1., rho) == 0, m, 0);
        s = hbt_so_start(100., 50.);
        check("T-O4 right end capped at rmax", s.right == 50. && s.r == 25., s.right, 50);
    }

    /* T-O5: the search is GADGET-4's loop (src/subfind/subfind_so.cc:282-400, transcribed below with rhoback = 1) step by step: profiles
       with a core, an underdense gap and a dense shell, so the mean density crosses rho more than once inside the bracket; radius and mass
       must be bitwise those of the transcription */
    {
        const double pi = M_PI; int ncases = 0, identical = 0, multi = 0, not_outermost = 0, nonzero = 0;
        for(int c = 0; c < 40; c++)
        {
            const double M0 = 5 + 10 * rnd(), a = 0.5 + rnd(), rs = 3 + 6 * rnd(), Ms = 20 + 200 * rnd(), rho = 0.02 + 0.05 * rnd(), rg = 2 + 4 * rnd(), mfl = 0.01;
            auto prof = [&](double r) {return M0 * r / (r + a) + ((r > rs) ? Ms * fmin(1., (r - rs) / 0.5) : 0.);};
            double L = 0, Rr = 3 * rg, R = 0.5 * (L + Rr), M = 0; int it = 0;
            for(;;)
            {
                M = prof(R); const double od = M / (4.0 * pi / 3.0 * R * R * R);
                if((Rr - L) > 1.0e-4 * L) {if(od > rho) {L = R;} else {Rr = R;} R = 0.5 * (L + Rr); if(++it > 10000) {break;}}
                else {break;}
            }
            {const double od = M / (4.0 * pi / 3.0 * R * R * R); if((od - rho) > 0.1 * rho) {R = M = 0;} else if(M < mfl) {R = M = 0;}}
            hbt_so_state s = hbt_so_start(rg, 1e30); while(hbt_so_bisect_step(&s, prof(s.r), rho)) {}
            double m, r; hbt_so_result(&s, rho, mfl, &m, &r);
            ncases++; identical += (m == M && r == R); nonzero += (m > 0);
            int ncross = 0; double rout = 0; bool above = true;
            for(int k = 1; k <= 30000; k++) {const double x = 3 * rg * k / 30000., ab = prof(x) / (4 * pi / 3 * x * x * x) > rho; if(ab != above) {ncross++; if(!ab) {rout = x;}} above = ab;}
            multi += (ncross >= 3); not_outermost += (ncross >= 3 && r > 0 && fabs(r - rout) > 1e-3 * rout);
        }
        check("T-O5 radius and mass bitwise as GADGET-4's loop, 40 profiles", identical == ncases, identical, ncases);
        check("T-O5 control: profiles with three or more crossings inside the bracket (at least 5)", multi >= 5, multi, 5);
        check("T-O5 control: profiles with a nonzero result (at least 20 of 40)", nonzero >= 20, nonzero, 20);
        printf("REPORT T-O5: %d of the profiles with several crossings end on an inner crossing (an outward search would take the outermost)\n", not_outermost);
    }
    printf("failures=%d\n", nfail);
    return nfail ? 1 : 0;
}
