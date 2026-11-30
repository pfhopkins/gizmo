/* Unit test (T-T1 to T-T4) for structure/hbt/hbt_tree_potential.h: the tree potential provider against the direct
   sum of hbt_unbind_core.h, and unbinding through it. Exit 0 only if every check passes. Units G = M = a = 1. */
#define NUMDIMS 3
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <vector>
#include <algorithm>
#include <iterator>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "mesh/kernel.h"
#include "structure/hbt/hbt_unbind_core.h"
#include "structure/hbt/hbt_kernel_gizmo.h"
#include "structure/hbt/hbt_tree_potential.h"

static int nfail = 0;
static void check(const char *name, bool ok, double val, double bar)
{
    printf("%s %s (%.4g, bar %.4g)\n", ok ? "PASS" : "FAIL", name, val, bar);
    if(!ok) {nfail++;}
}

static uint64_t rng_state = 4202611;
static double rnd() {rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17; return (double)(rng_state >> 11) / 9007199254740992.0;}

struct Set
{
    std::vector<double> pos, vel, mass, h, u;
    long n() const {return (long)mass.size();}
    hbt_particles view() const {hbt_particles q; q.pos = pos.data(); q.vel = vel.data(); q.mass = mass.data(); q.h = h.data(); q.utherm = u.data(); return q;}
    void add(const double *x, const double *v, double m, double hh)
    {
        for(int k = 0; k < 3; k++) {pos.push_back(x[k]); vel.push_back(v[k]);}
        mass.push_back(m); h.push_back(hh); u.push_back(0);
    }
};

static void random_direction(double len, double *x)
{
    double z = 2 * rnd() - 1, phi = 2 * M_PI * rnd(), s = sqrt(1 - z * z);
    x[0] = len * s * cos(phi); x[1] = len * s * sin(phi); x[2] = len * z;
}

static void add_plummer(Set &s, long nstar, double mstar, double hh, double scale)
{
    for(long i = 0; i < nstar; i++)
    {
        double r; do {r = 1. / sqrt(pow(rnd() * 0.999 + 1e-10, -2. / 3.) - 1.);} while(r > 20);
        double q, g; do {q = rnd(); g = 0.1 * rnd();} while(g > q * q * pow(1 - q * q, 3.5));
        double x[3], v[3]; random_direction(scale * r, x); random_direction(q * sqrt(2.) * pow(1 + r * r, -0.25), v);
        s.add(x, v, mstar, hh);
    }
}

static void add_fast(Set &s, long nfast, double mstar, double hh, double mtot)
{
    for(long i = 0; i < nfast; i++)
    {
        double r; do {r = 1. / sqrt(pow(rnd() * 0.999 + 1e-10, -2. / 3.) - 1.);} while(r > 20);
        double x[3], v[3]; random_direction(r, x); random_direction((1.5 + 1.5 * rnd()) * sqrt(2. * mtot) * pow(1 + r * r, -0.25), v);
        s.add(x, v, mstar, hh);
    }
}

static std::vector<long> iota(long n, long first = 0) {std::vector<long> d(n); for(long i = 0; i < n; i++) {d[i] = first + i;} return d;}

typedef hbt_direct_potential<hbt_gizmo_pair_potential> Direct;
typedef hbt_tree_potential<hbt_gizmo_pair_potential> Tree;

static Tree make_tree(const Set &s, double box, double theta, int leaf, long direct_below)
{
    Tree t; t.q = s.view(); t.box = box; t.par = hbt_tree_params_default(); t.par.theta = theta; t.par.leaf_size = leaf; t.par.direct_below = direct_below;
    return t;
}

/* max relative difference of two potentials over the targets */
static double maxrel(const std::vector<double> &a, const std::vector<double> &b, const std::vector<long> &tgt)
{
    double e = 0; for(long p : tgt) {e = std::max(e, fabs(a[p] - b[p]) / fabs(b[p]));} return e;
}

template <typename Provider>
static std::vector<long> unbind_with(const Set &s, const Provider &prov, const hbt_unbind_params &par, int *status)
{
    long n = s.n(); std::vector<long> d = iota(n), removed(n); std::vector<double> pot(n), energy(n), work(n);
    hbt_unbind_info info;
    long nb = hbt_unbind(par, s.view(), prov, d.data(), n, pot.data(), energy.data(), removed.data(), work.data(), &info);
    *status = info.status; d.resize(nb); return d;
}

int main()
{
    hbt_tree_params def = hbt_tree_params_default();
    check("defaults: theta 0.5", def.theta == 0.5, def.theta, 0.5);
    check("defaults: leaf size 8, direct sum up to 2000 sources", def.leaf_size == 8 && def.direct_below == 2000, def.leaf_size, 8);

    { /* T-T1: exactness with everything opened */
        const double box = 100; Set s;   /* the set spans 40 per axis, less than half a period */
        add_plummer(s, 4000, 1. / 4000, 0.01, 1.0);
        for(long i = 0; i < 1000; i++) {double x[3] = {40 * (rnd() - 0.5), 40 * (rnd() - 0.5), 40 * (rnd() - 0.5)}, v[3] = {0, 0, 0}; s.add(x, v, 1e-3 * (0.5 + rnd()), 0.01);}
        const long n = s.n();
        for(long p = 0; p < n; p++)
        {
            const double u = rnd(); s.h[p] = (u < 0.1) ? 0. : ((u < 0.2) ? 3.0 * rnd() : 0.002 + 0.1 * rnd());   /* 10% unsoftened, 10% larger than the core */
            for(int k = 0; k < 3; k++) {s.pos[3 * p + k] += 99.0; if(s.pos[3 * p + k] >= box) {s.pos[3 * p + k] -= box;} if(s.pos[3 * p + k] < 0) {s.pos[3 * p + k] += box;}}   /* across the periodic edge */
        }
        Direct dir; dir.q = s.view(); dir.box = box;
        std::vector<long> all = iota(n), tgt = iota(3000), src = iota(2000, 3000);
        std::vector<double> ref(n), out(n), ref2(n), out2(n);
        dir.sum(all.data(), n, all.data(), n, ref.data()); dir.sum(tgt.data(), 3000, src.data(), 2000, ref2.data());
        const int leaves[3] = {1, 8, 64};
        for(int l = 0; l < 3; l++)
        {
            Tree t = make_tree(s, box, 0.0, leaves[l], 0);
            t.sum(all.data(), n, all.data(), n, out.data()); t.sum(tgt.data(), 3000, src.data(), 2000, out2.data());
            char name[200];
            snprintf(name, 200, "T-T1 theta 0, leaf size %d: tree vs direct sum, max relative", leaves[l]); check(name, maxrel(out, ref, all) <= 1e-12, maxrel(out, ref, all), 1e-12);
            snprintf(name, 200, "T-T1 theta 0, leaf size %d: sources differ from targets", leaves[l]); check(name, maxrel(out2, ref2, tgt) <= 1e-12, maxrel(out2, ref2, tgt), 1e-12);
        }
        /* with theta 0.5 the softened part must still be exact: targets with kernel radius 3 see every source inside 3 exactly */
        Tree t = make_tree(s, box, 0.5, 8, 0); t.sum(all.data(), n, all.data(), n, out.data());
        double e = maxrel(out, ref, all);
        check("T-T1 theta 0.5 with kernel radii up to 3 (larger than the core): max relative error", e <= 2e-2, e, 2e-2);
    }
    { /* T-T1: degenerate sets */
        Set s; double x[3] = {1, 2, 3}, v[3] = {0, 0, 0};
        for(int i = 0; i < 100; i++) {s.add(x, v, 0.01, 0.5);}
        Direct dir; dir.q = s.view(); dir.box = 0; Tree t = make_tree(s, 0, 0.5, 8, 0);
        std::vector<long> all = iota(100); std::vector<double> ref(100), out(100);
        dir.sum(all.data(), 100, all.data(), 100, ref.data()); t.sum(all.data(), 100, all.data(), 100, out.data());
        check("T-T1 100 softened particles at one point", maxrel(out, ref, all) <= 1e-12, maxrel(out, ref, all), 1e-12);
        t.sum(all.data(), 100, all.data(), 1, out.data()); dir.sum(all.data(), 100, all.data(), 1, ref.data());
        check("T-T1 one source: self excluded, others see it", out[0] == 0 && out[1] == ref[1], out[1], ref[1]);
        out[5] = 7; t.sum(all.data(), 100, all.data(), 0, out.data());
        check("T-T1 no sources: zero", out[5] == 0, out[5], 0);
    }
    { /* T-T2: accuracy */
        Set s; add_plummer(s, 20000, 1. / 20000, 0.01, 1.0);
        const long n = s.n(); Direct dir; dir.q = s.view(); dir.box = 0;
        std::vector<long> all = iota(n); std::vector<double> ref(n), out(n);
        dir.sum(all.data(), n, all.data(), n, ref.data());
        const double thetas[3] = {0.7, 0.5, 0.3}; double rms[3], med5 = 0, max5 = 0;
        for(int k = 0; k < 3; k++)
        {
            Tree t = make_tree(s, 0, thetas[k], 8, 0); t.sum(all.data(), n, all.data(), n, out.data());
            std::vector<double> err(n); double s2 = 0;
            for(long p = 0; p < n; p++) {err[p] = fabs(out[p] - ref[p]) / fabs(ref[p]); s2 += err[p] * err[p];}
            rms[k] = sqrt(s2 / n);
            std::sort(err.begin(), err.end());
            printf("theta %.1f: relative error median %.3g, rms %.3g, max %.3g\n", thetas[k], err[n / 2], rms[k], err[n - 1]);
            if(k == 1) {med5 = err[n / 2]; max5 = err[n - 1];}
        }
        check("T-T2 theta 0.5: median relative error", med5 <= 1e-3, med5, 1e-3);
        check("T-T2 theta 0.5: maximum relative error", max5 <= 2e-2, max5, 2e-2);
        check("T-T2 rms error falls from theta 0.7 to 0.5 to 0.3", rms[0] > rms[1] && rms[1] > rms[2] && rms[2] > 0, rms[2], rms[0]);
    }
    { /* T-T3: unbinding through the tree */
        Set s; add_plummer(s, 1000, 1e-3, 0.01, 1.0); add_fast(s, 100, 1e-3, 0.01, 1.1);
        hbt_unbind_params par = hbt_unbind_params_default();
        Direct dir; dir.q = s.view(); dir.box = 0; Tree t = make_tree(s, 0, 0.5, 8, 0);
        int st1, st2; std::vector<long> bd = unbind_with(s, dir, par, &st1), bt = unbind_with(s, t, par, &st2);
        long kept = 0, fast = 0; for(long p : bt) {if(p < 1000) {kept++;} else {fast++;}}
        std::vector<long> sym; std::set_symmetric_difference(bd.begin(), bd.end(), bt.begin(), bt.end(), std::back_inserter(sym));
        check("T-T3 tree unbinding: Plummer stars kept, fraction", kept >= 990, kept / 1000., 0.99);
        check("T-T3 tree unbinding: fast stars removed, fraction", 100 - fast >= 99, (100 - fast) / 100., 0.99);
        check("T-T3 status 0 with both providers", st1 == 0 && st2 == 0, st2, 0);
        check("T-T3 bound set differs from the direct-sum result by at most 5 stars", sym.size() <= 5, (double)sym.size(), 5);
    }
    { /* T-T7 (review): a node must not be taken as a point mass while one of its particles is inside the pair kernel radius */
        Set s; double v[3] = {0, 0, 0}, a[3] = {0, 0, 0}, b[3] = {1, 0, 0}, c[3] = {-1.55, 0, 0};
        s.add(a, v, 1, 0); s.add(b, v, 1, 0); s.add(c, v, 1, 2.0);   /* target c with kernel radius 2 sees a at 1.55 (softened), the pair's centre of mass at 2.05 */
        Direct dir; dir.q = s.view(); dir.box = 0; Tree t = make_tree(s, 0, 0.5, 1, 0);
        long tgt[1] = {2}, src[2] = {0, 1}; double ref[3], out[3];
        dir.sum(tgt, 1, src, 2, ref); t.sum(tgt, 1, src, 2, out);
        check("T-T7 softened pair inside an otherwise acceptable node: equal to the direct sum", fabs(out[2] - ref[2]) <= 1e-12 * fabs(ref[2]), out[2], ref[2]);
        /* invariant on a clustered set with mixed kernel radii, targets inside and outside the source cube */
        Set m; add_plummer(m, 6000, 1. / 6000, 0.01, 1.0);
        for(long p = 0; p < m.n(); p++) {const double u = rnd(); m.h[p] = (u < 0.1) ? 0. : ((u < 0.3) ? 2.0 * rnd() : 0.002 + 0.1 * rnd()); if(p % 50 == 0) {m.mass[p] = 0;}}
        for(long i = 0; i < 500; i++) {double x[3]; random_direction(25 + 30 * rnd(), x); m.add(x, v, 1e-4, (i % 2) ? 4.0 * rnd() : 0.);}   /* far targets, outside the cube */
        const long nsrc = 6000, n = m.n(); std::vector<long> srcs = iota(nsrc), all = iota(n);
        const double thetas[2] = {0.5, 0.7}; double worst = 1e300, emax = 0; long naccept = 0;
        Direct dm; dm.q = m.view(); dm.box = 0; std::vector<double> rf(n), ot(n);
        dm.sum(all.data(), n, srcs.data(), nsrc, rf.data());
        for(int k = 0; k < 2; k++)
        {
            Tree tm = make_tree(m, 0, thetas[k], 8, 0);
            hbt_tree_storage st; st.build(m.view(), 0, srcs.data(), nsrc, 8); const hbt_tree_view tv = st.view();
            for(long p = 0; p < n; p++)
            {
                double xt[3]; for(int j = 0; j < 3; j++) {xt[j] = m.pos[3 * p + j] - st.ref[j];}
                long na = 0; const double mg = hbt_tree_min_margin(tv, xt, m.h[p], thetas[k] * thetas[k], &na);
                if(mg < worst) {worst = mg;} naccept += na;
            }
            if(k == 0) {tm.sum(all.data(), n, srcs.data(), nsrc, ot.data()); emax = maxrel(ot, rf, all);}
        }
        check("T-T7 no accepted node holds a source within the pair kernel radius of the target (smallest margin > 0)", worst > 0, worst, 0);
        check("T-T7 the walks accept nodes (the invariant is exercised)", naccept > 100000, (double)naccept, 100000);
        check("T-T7 theta 0.5, sources differ from targets, targets outside the cube, zero-mass sources: max relative error", emax <= 2e-2, emax, 2e-2);
    }
    { /* T-T8 (review): flat set, exactness with everything opened; periodic span guard; direct-sum rule by pair count; threads */
        Set s; double v[3] = {0, 0, 0};
        for(long i = 0; i < 3000; i++) {double x[3] = {10 * rnd(), 0.001 * rnd(), 5.0}; s.add(x, v, 1e-3, (i % 3) ? 0.05 : 0.);}
        Direct dir; dir.q = s.view(); dir.box = 0; std::vector<long> all = iota(3000); std::vector<double> ref(3000), out(3000);
        dir.sum(all.data(), 3000, all.data(), 3000, ref.data());
        Tree t0 = make_tree(s, 0, 0.0, 8, 0); t0.sum(all.data(), 3000, all.data(), 3000, out.data());
        check("T-T8 flat set (thin slab), theta 0: equal to the direct sum", maxrel(out, ref, all) <= 1e-12, maxrel(out, ref, all), 1e-12);
        /* period 16: the set spans 10 > half a period, so unwrapping is not unique: the provider must use the per-pair images of the direct sum */
        Direct dp; dp.q = s.view(); dp.box = 16; dp.sum(all.data(), 3000, all.data(), 3000, ref.data());
        Tree tp = make_tree(s, 16, 0.5, 8, 0); tp.sum(all.data(), 3000, all.data(), 3000, out.data());
        check("T-T8 set wider than half a period: bit-identical to the direct sum with nearest images", memcmp(ref.data(), out.data(), 3000 * sizeof(double)) == 0, maxrel(out, ref, all), 0);
        Tree tn = make_tree(s, 0, -0.5, 8, 0); tn.sum(all.data(), 3000, all.data(), 3000, out.data()); dir.sum(all.data(), 3000, all.data(), 3000, ref.data());
        check("T-T8 negative theta counts as 0 (everything opened)", maxrel(out, ref, all) <= 1e-12, maxrel(out, ref, all), 1e-12);
#ifdef _OPENMP
        Tree th = make_tree(s, 0, 0.5, 8, 0); std::vector<double> o1(3000), o4(3000);
        omp_set_num_threads(1); th.sum(all.data(), 3000, all.data(), 3000, o1.data()); omp_set_num_threads(4); th.sum(all.data(), 3000, all.data(), 3000, o4.data());
        check("T-T8 OpenMP: 1 and 4 threads bit-identical", memcmp(o1.data(), o4.data(), 3000 * sizeof(double)) == 0, 0, 0);
#else
        printf("T-T8 OpenMP check not compiled (no -fopenmp)\n");
#endif
    }
    { /* T-T4: few pairs go to the direct sum (sources x targets <= direct_below^2) */
        Set s; add_plummer(s, 3000, 1. / 3000, 0.01, 1.0);
        Direct dir; dir.q = s.view(); dir.box = 0; Tree t = make_tree(s, 0, 0.5, 8, 2000);
        std::vector<long> all = iota(3000); std::vector<double> ref(3000), out(3000), big(3000);
        dir.sum(all.data(), 2000, all.data(), 2000, ref.data()); t.sum(all.data(), 2000, all.data(), 2000, out.data());
        check("T-T4 2000 x 2000 pairs (= direct_below^2): bit-identical to the direct sum", memcmp(ref.data(), out.data(), 2000 * sizeof(double)) == 0, 0, 0);
        dir.sum(all.data(), 3000, all.data(), 100, ref.data()); t.sum(all.data(), 3000, all.data(), 100, out.data());
        check("T-T4 100 sources, 3000 targets (an update pass of a small set): direct sum", memcmp(ref.data(), out.data(), 3000 * sizeof(double)) == 0, 0, 0);
        Tree tu = make_tree(s, 0, 0.5, 8, 500); tu.sum(all.data(), 3000, all.data(), 100, out.data());
        check("T-T4 100 sources, 3000 targets with direct_below 500 (pairs above the limit): tree, within 2e-2", memcmp(ref.data(), out.data(), 3000 * sizeof(double)) != 0 && maxrel(out, ref, all) <= 2e-2, maxrel(out, ref, all), 2e-2);
        dir.sum(all.data(), 3000, all.data(), 3000, ref.data()); t.sum(all.data(), 3000, all.data(), 3000, big.data());
        check("T-T4 control: 3000 sources use the tree (result differs from the direct sum, within 2e-2)", memcmp(ref.data(), big.data(), 3000 * sizeof(double)) != 0 && maxrel(big, ref, all) <= 2e-2, maxrel(big, ref, all), 2e-2);
    }
    printf("failures=%d\n", nfail);
    return nfail ? 1 : 0;
}
