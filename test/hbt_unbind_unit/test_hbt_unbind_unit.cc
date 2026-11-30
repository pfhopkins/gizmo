/* Unit test (T-U1, T-U2) for structure/hbt/hbt_unbind_core.h: softened direct-sum potential against an independent
   long-double reference, and the GADGET-4 unbinding loop on a Plummer sphere with added unbound stars.
   Exit 0 only if every check passes. Units G = M = a_Plummer = 1 unless stated. */
#define NUMDIMS 3
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <vector>
#include <algorithm>
#include "mesh/kernel.h"
#include "structure/hbt/hbt_unbind_core.h"
#include "structure/hbt/hbt_kernel_gizmo.h"

static int nfail = 0;
static void check(const char *name, bool ok, double val, double bar)
{
    printf("%s %s (%.4g, bar %.4g)\n", ok ? "PASS" : "FAIL", name, val, bar);
    if(!ok) {nfail++;}
}

static uint64_t rng_state = 20261125;
static double rnd() {rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17; return (double)(rng_state >> 11) / 9007199254740992.0;}

struct Set
{
    std::vector<double> pos, vel, mass, h, u;
    long n() const {return (long)mass.size();}
    hbt_particles view() const {hbt_particles q; q.pos = pos.data(); q.vel = vel.data(); q.mass = mass.data(); q.h = h.data(); q.utherm = u.data(); return q;}
    void add(const double *x, const double *v, double m, double hh, double uu)
    {
        for(int k = 0; k < 3; k++) {pos.push_back(x[k]); vel.push_back(v[k]);}
        mass.push_back(m); h.push_back(hh); u.push_back(uu);
    }
};

/* cubic-spline softened potential of a unit mass, written out independently of mesh/kernel.h (Springel, Yoshida & White 2001, eq. 71) */
static long double ref_phi(long double r, long double h)
{
    if(h <= 0 || r >= h) {return -1.0L / r;}
    long double u = r / h, w;
    if(u < 0.5L) {w = 16.0L / 3.0L * u * u - 48.0L / 5.0L * u * u * u * u + 32.0L / 5.0L * u * u * u * u * u - 14.0L / 5.0L;}
    else {w = 1.0L / (15.0L * u) + 32.0L / 3.0L * u * u - 16.0L * u * u * u + 48.0L / 5.0L * u * u * u * u - 32.0L / 15.0L * u * u * u * u * u - 16.0L / 5.0L;}
    return w / h;
}

static long double ref_wrap(long double dx, double box) {if(box > 0) {while(dx > 0.5L * box) {dx -= box;} while(dx < -0.5L * box) {dx += box;}} return dx;}

static long double ref_potential(const Set &s, const std::vector<long> &src, long p, double box)
{
    long double sum = 0;
    for(long j : src)
    {
        if(j == p) {continue;}
        long double r2 = 0;
        for(int k = 0; k < 3; k++) {long double dx = ref_wrap((long double)s.pos[3 * p + k] - (long double)s.pos[3 * j + k], box); r2 += dx * dx;}
        sum += (long double)s.mass[j] * ref_phi(sqrtl(r2), (long double)std::max(s.h[p], s.h[j]));
    }
    return sum;
}

/* binding energies of the set d in its own frame, as GADGET-4 subfind_unbind.cc:156-221, from scratch in long double */
static std::vector<long double> ref_energies(const Set &s, const std::vector<long> &d, const hbt_unbind_params &par, std::vector<long double> &pot)
{
    pot.assign(d.size(), 0);
    size_t imin = 0;
    for(size_t i = 0; i < d.size(); i++) {pot[i] = ref_potential(s, d, d[i], par.box) * par.G / par.fac_comov_to_phys; if(pot[i] < pot[imin]) {imin = i;}}
    long double m = 0, c[3] = {0, 0, 0}, v[3] = {0, 0, 0};
    for(long p : d)
    {
        m += s.mass[p];
        for(int k = 0; k < 3; k++) {c[k] += s.mass[p] * ref_wrap((long double)s.pos[3 * p + k] - (long double)s.pos[3 * d[imin] + k], par.box); v[k] += (long double)s.mass[p] * s.vel[3 * p + k];}
    }
    for(int k = 0; k < 3; k++) {c[k] = c[k] / m + s.pos[3 * d[imin] + k]; v[k] /= m;}
    std::vector<long double> e(d.size());
    for(size_t i = 0; i < d.size(); i++)
    {
        long double v2 = 0;
        for(int k = 0; k < 3; k++)
        {
            long double dv = par.fac_vel_to_phys * (s.vel[3 * d[i] + k] - v[k]) + par.fac_hubbleflow * par.fac_comov_to_phys * ref_wrap((long double)s.pos[3 * d[i] + k] - c[k], par.box);
            v2 += dv * dv;
        }
        e[i] = pot[i] + 0.5L * v2 + s.u[d[i]];
    }
    return e;
}

struct Result {std::vector<long> bound, last_removed; std::vector<double> pot, energy; int status, iterations;};

static Result run_unbind(const Set &s, std::vector<long> d, const hbt_unbind_params &par)
{
    Result r; long n = s.n();
    r.pot.assign(n, 0); r.energy.assign(n, 0);
    std::vector<long> removed(d.size()); std::vector<double> work(n);
    hbt_direct_potential<hbt_gizmo_pair_potential> prov; prov.q = s.view(); prov.box = par.box;
    hbt_unbind_info info;
    long nb = hbt_unbind(par, s.view(), prov, d.data(), (long)d.size(), r.pot.data(), r.energy.data(), removed.data(), work.data(), &info);
    r.bound.assign(d.begin(), d.begin() + nb); r.last_removed.assign(removed.begin(), removed.begin() + info.last_removed);
    r.status = info.status; r.iterations = info.iterations;
    return r;
}

static void random_direction(double len, double *x)
{
    double z = 2 * rnd() - 1, phi = 2 * M_PI * rnd(), s = sqrt(1 - z * z);
    x[0] = len * s * cos(phi); x[1] = len * s * sin(phi); x[2] = len * z;
}

/* Plummer sphere in virial equilibrium (Aarseth, Henon & Wielen 1974), nstar stars of mass mstar; speeds scaled by vfac */
static void add_plummer(Set &s, long nstar, double mstar, double hh, double vfac)
{
    for(long i = 0; i < nstar; i++)
    {
        double r; do {r = 1. / sqrt(pow(rnd() * 0.999 + 1e-10, -2. / 3.) - 1.);} while(r > 20);
        double q, g; do {q = rnd(); g = 0.1 * rnd();} while(g > q * q * pow(1 - q * q, 3.5));
        double x[3], v[3]; random_direction(r, x); random_direction(vfac * q * sqrt(2.) * pow(1 + r * r, -0.25), v);
        s.add(x, v, mstar, hh, 0);
    }
}

/* nfast stars with the Plummer radial distribution and speeds f * v_esc, f uniform in [f0, f1]; v_esc for total mass mtot */
static void add_fast(Set &s, long nfast, double mstar, double hh, double mtot, double f0, double f1)
{
    for(long i = 0; i < nfast; i++)
    {
        double r; do {r = 1. / sqrt(pow(rnd() * 0.999 + 1e-10, -2. / 3.) - 1.);} while(r > 20);
        double x[3], v[3]; random_direction(r, x); random_direction((f0 + (f1 - f0) * rnd()) * sqrt(2. * mtot) * pow(1 + r * r, -0.25), v);
        s.add(x, v, mstar, hh, 0);
    }
}

static std::vector<long> iota(long n) {std::vector<long> d(n); for(long i = 0; i < n; i++) {d[i] = i;} return d;}

int main()
{
    hbt_unbind_params par = hbt_unbind_params_default();
    printf("defaults: frame %g potential %g min_removed %ld min_len %ld max_iter %d\n", par.frac_frame_update, par.frac_potential_update, par.min_removed_per_pass, par.min_len, par.max_iter);
    check("defaults are GADGET-4's (0.02, 0.20, 5, 20, 500)", par.frac_frame_update == 0.02 && par.frac_potential_update == 0.20 && par.min_removed_per_pass == 5 && par.min_len == 20 && par.max_iter == 500, 0, 0);

    { /* T-U1: potential */
        Set s; const long n = 2000; const double box = 10;
        for(long i = 0; i < n; i++)
        {
            double x[3] = {box * rnd(), box * rnd(), box * rnd()}, v[3] = {0, 0, 0};
            s.add(x, v, 0.5 + rnd(), (rnd() < 0.1) ? 0. : 0.05 + 1.45 * rnd(), 0);
        }
        std::vector<long> all = iota(n), tgt(all.begin(), all.begin() + 1500), src(all.begin() + 1500, all.end());
        hbt_direct_potential<hbt_gizmo_pair_potential> prov; prov.q = s.view(); prov.box = box;
        std::vector<double> full(n), part(n), rest(n);
        prov.sum(all.data(), n, all.data(), n, full.data());
        prov.sum(tgt.data(), 1500, tgt.data(), 1500, part.data());
        prov.sum(tgt.data(), 1500, src.data(), 500, rest.data());
        double e1 = 0, e2 = 0; long ninside = 0;
        for(long p = 0; p < n; p++) {long double ref = ref_potential(s, all, p, box); e1 = std::max(e1, (double)fabsl((full[p] - ref) / ref));}
        for(long p = 0; p < 1500; p++) {e2 = std::max(e2, fabs((part[p] + rest[p] - full[p]) / full[p]));}
        for(long p = 0; p < 200; p++) {for(long j = 0; j < n; j++) {if(j != p) {double r2 = 0; for(int k = 0; k < 3; k++) {double dx = hbt_nearest(s.pos[3 * p + k] - s.pos[3 * j + k], box); r2 += dx * dx;} if(sqrt(r2) < std::max(s.h[p], s.h[j])) {ninside++;}}}}
        check("T-U1a direct sum vs long-double reference, max relative", e1 <= 1e-12, e1, 1e-12);
        check("T-U1a softened pairs are exercised (pairs inside the kernel among 200 rows)", ninside > 1000, (double)ninside, 1000);
        check("T-U1b partial sums add up to the full sum, max relative", e2 <= 1e-12, e2, 1e-12);
    }

    const long NP = 1000, NF = 100; const double mstar = 1. / NP, hsoft = 0.01;
    Set s; add_plummer(s, NP, mstar, hsoft, 1.0); add_fast(s, NF, mstar, hsoft, 1.1, 1.5, 3.0);
    par.G = 1; par.fac_vel_to_phys = 1; par.fac_hubbleflow = 0; par.fac_comov_to_phys = 1; par.box = 0;
    Result base = run_unbind(s, iota(NP + NF), par);
    { /* T-U2a, e */
        long kept = 0, fastkept = 0;
        for(long p : base.bound) {if(p < NP) {kept++;} else {fastkept++;}}
        check("T-U2a Plummer stars kept, fraction", kept >= 0.99 * NP, (double)kept / NP, 0.99);
        check("T-U2a fast stars removed, fraction", NF - fastkept >= 0.99 * NF, (double)(NF - fastkept) / NF, 0.99);
        check("T-U2a status", base.status == 0, base.status, 0);
        std::vector<long double> rpot; std::vector<long double> re = ref_energies(s, base.bound, par, rpot);
        double ep = 0, ee = 0, emax = 0;
        for(size_t i = 0; i < base.bound.size(); i++) {emax = std::max(emax, (double)fabsl(re[i]));}
        for(size_t i = 0; i < base.bound.size(); i++)
        {
            ep = std::max(ep, (double)fabsl((base.pot[base.bound[i]] - rpot[i]) / rpot[i]));
            ee = std::max(ee, (double)fabsl(base.energy[base.bound[i]] - re[i]) / emax);
        }
        check("T-U2e final potentials vs from-scratch reference, max relative", ep <= 1e-10, ep, 1e-10);
        check("T-U2e final energies vs from-scratch reference, max over largest |E|", ee <= 1e-10, ee, 1e-10);
        long npos = 0; for(long p : base.bound) {if(base.energy[p] > 0) {npos++;}}
        check("T-U2a no bound member has positive energy", npos == 0, (double)npos, 0);
    }
    { /* T-U2b: boost and translation */
        Set t = s; const double dv[3] = {7.5, -3.25, 11.0}, dx[3] = {100, -50, 25};
        for(long p = 0; p < t.n(); p++) {for(int k = 0; k < 3; k++) {t.vel[3 * p + k] += dv[k]; t.pos[3 * p + k] += dx[k];}}
        Result r = run_unbind(t, iota(NP + NF), par);
        check("T-U2b bound set unchanged by boost and translation", r.bound == base.bound, (double)r.bound.size(), (double)base.bound.size());
    }
    { /* T-U2c: permuted input list */
        std::vector<long> d = iota(NP + NF);
        for(long i = (long)d.size() - 1; i > 0; i--) {std::swap(d[i], d[(long)(rnd() * (i + 1))]);}
        Result r = run_unbind(s, d, par);
        bool same = (r.bound == base.bound);
        if(same) {for(long p : base.bound) {if(memcmp(&r.energy[p], &base.energy[p], sizeof(double)) != 0) {same = false;}}}
        check("T-U2c permuted list: same set, bit-identical energies", same, (double)r.bound.size(), (double)base.bound.size());
    }
    { /* T-U2d: comoving coordinates with Hubble flow */
        const double a = 0.1, H = 0.05;
        Set t = s; hbt_unbind_params pc = par; pc.fac_vel_to_phys = 1. / a; pc.fac_hubbleflow = H; pc.fac_comov_to_phys = a; pc.box = 1000.;
        for(long p = 0; p < t.n(); p++) {for(int k = 0; k < 3; k++) {t.pos[3 * p + k] = t.pos[3 * p + k] / a + 999.5; if(t.pos[3 * p + k] >= 1000.) {t.pos[3 * p + k] -= 1000.;} t.vel[3 * p + k] *= a;} t.h[p] /= a; t.u[p] = (p % 7 == 0) ? 0.01 : 0.;}
        Result r = run_unbind(t, iota(NP + NF), pc);
        std::vector<long double> rpot; std::vector<long double> re = ref_energies(t, r.bound, pc, rpot);
        double ee = 0, emax = 0;
        for(size_t i = 0; i < r.bound.size(); i++) {emax = std::max(emax, (double)fabsl(re[i]));}
        for(size_t i = 0; i < r.bound.size(); i++) {ee = std::max(ee, (double)fabsl(r.energy[r.bound[i]] - re[i]) / emax);}
        check("T-U2d comoving + Hubble flow + periodic wrap: energies vs reference", ee <= 1e-12, ee, 1e-12);
        /* Hubble flow (H r up to 1 at the edge) and thermal energy add to the energies: outer stars leave, none joins */
        check("T-U2d Hubble flow and thermal energy only remove members (count not above the static case)", r.bound.size() <= base.bound.size() && r.bound.size() > 0.9 * NP, (double)r.bound.size(), (double)base.bound.size());
        Result r2 = run_unbind(t, r.bound, pc);
        check("T-U2d second call removes nothing", r2.bound == r.bound, (double)r2.bound.size(), (double)r.bound.size());
    }
    { /* T-U2f: control, nothing bound */
        Set t; add_fast(t, 500, 1. / 500, hsoft, 1.0, 3.0, 3.0);
        Result r = run_unbind(t, iota(500), par);
        check("T-U2f control: all stars at 3 v_esc, result below the minimum length", (long)r.bound.size() < par.min_len, (double)r.bound.size(), (double)par.min_len);
    }
    { /* T-U2g: small set */
        Set t; add_plummer(t, 10, 0.1, hsoft, 0.3); add_fast(t, 2, 0.1, hsoft, 1.2, 2.0, 3.0);
        hbt_unbind_params ps = par; ps.min_removed_per_pass = 1; ps.min_len = 10;
        Result r = run_unbind(t, iota(12), ps);
        check("T-U2g 10 cold stars + 2 fast: exactly the 10", r.bound == iota(10), (double)r.bound.size(), 10);
    }
    { /* T-U2g2: per-pass minimum 0 counts as 1 */
        Set t; add_plummer(t, 10, 0.1, hsoft, 0.3); add_fast(t, 2, 0.1, hsoft, 1.2, 2.0, 3.0);
        hbt_unbind_params ps = par; ps.min_removed_per_pass = 0; ps.min_len = 10;
        Result r = run_unbind(t, iota(12), ps);
        check("T-U2g2 per-pass minimum 0: still exactly the 10", r.bound == iota(10), (double)r.bound.size(), 10);
    }
    { /* T-U2c2: permuted storage order of the particles */
        const long n = s.n(); std::vector<long> perm = iota(n);
        for(long i = n - 1; i > 0; i--) {std::swap(perm[i], perm[(long)(rnd() * (i + 1))]);}
        Set t; for(long i = 0; i < n; i++) {long p = perm[i]; t.add(&s.pos[3 * p], &s.vel[3 * p], s.mass[p], s.h[p], s.u[p]);}
        Result r = run_unbind(t, iota(n), par);
        std::vector<long> back; double ee = 0, emax = 0;
        for(long i : r.bound) {back.push_back(perm[i]); emax = std::max(emax, fabs(base.energy[perm[i]])); ee = std::max(ee, fabs(r.energy[i] - base.energy[perm[i]]));}
        std::sort(back.begin(), back.end());
        check("T-U2c2 permuted storage: same particles bound", back == base.bound, (double)back.size(), (double)base.bound.size());
        check("T-U2c2 permuted storage: energies, max over largest |E|", ee / emax <= 1e-12, ee / emax, 1e-12);
    }
    { /* T-U2i: stop after k potential evaluations: the corrected potential equals the potential of (members + last removed) */
        int nstopped = 0, nupdate = 0; double ep = 0;
        for(int k = 1; k <= 4; k++)
        {
            hbt_unbind_params pk = par; pk.max_iter = k;
            Result r = run_unbind(s, iota(NP + NF), pk);
            if(r.status != 1) {continue;}
            nstopped++; if(r.iterations >= 2 && k == 1) {nupdate++;}
            std::vector<long> src = r.bound; src.insert(src.end(), r.last_removed.begin(), r.last_removed.end());
            for(long p : r.bound) {long double ref = ref_potential(s, src, p, par.box) * par.G / par.fac_comov_to_phys; ep = std::max(ep, (double)fabsl((r.pot[p] - ref) / ref));}
        }
        check("T-U2i iteration limit reported (status 1) for small limits, cases", nstopped >= 2, nstopped, 2);
        check("T-U2i the limit-1 case stops in a correction pass", nupdate == 1, nupdate, 1);
        check("T-U2i potentials after correction passes vs reference, max relative", ep <= 1e-10, ep, 1e-10);
        check("T-U2i full run needs at least 3 potential evaluations (full, correction, full)", base.iterations >= 3, base.iterations, 3);
    }
    { /* T-U2h: the per-pass limit: 5 fast particles shift the frame so that every cold one starts with positive energy */
        Set t; double v0[3] = {0, 0, 0}, vf[3] = {80, 0, 0};
        for(int i = 0; i < 35; i++)
        {
            double x[3]; for(int k = 0; k < 3; k++) {x[k] = sqrt(-2 * log(rnd() + 1e-300)) * cos(2 * M_PI * rnd());}
            t.add(x, (i < 30) ? v0 : vf, 1.0, 0.1, 0);
        }
        Result r = run_unbind(t, iota(35), par);
        check("T-U2h cold clump of 30 kept whole, 5 fast removed", r.bound == iota(30), (double)r.bound.size(), 30);
        hbt_unbind_params pa = par; pa.frac_frame_update = 1.0; pa.min_removed_per_pass = 1000;
        Result ra = run_unbind(t, iota(35), pa);
        check("T-U2h control: all positive energies removed in one pass dissolves the clump", (long)ra.bound.size() < par.min_len, (double)ra.bound.size(), (double)par.min_len);
    }
    { /* T-U2j: edge cases */
        Set t; add_plummer(t, 4, 0.25, hsoft, 0.3);
        Result r = run_unbind(t, iota(4), par);
        check("T-U2j 4 particles (below the per-pass minimum): returned unchanged, status 0", r.bound.size() == 4 && r.status == 0, (double)r.bound.size(), 4);
        Set z; add_plummer(z, 30, 0.0, hsoft, 0.3);
        check("T-U2j zero masses: status 2", run_unbind(z, iota(30), par).status == 2, 0, 0);
        Set c; add_plummer(c, 30, 1. / 30, 0.0, 0.3); for(int k = 0; k < 3; k++) {c.pos[3 + k] = c.pos[k];}
        check("T-U2j coincident unsoftened pair: status 2", run_unbind(c, iota(30), par).status == 2, 0, 0);
    }
    { /* rank order helper */
        std::vector<long> d = base.bound; hbt_sort_by_binding_energy(d.data(), (long)d.size(), base.energy.data());
        bool ok = true; for(size_t i = 1; i < d.size(); i++) {if(base.energy[d[i]] < base.energy[d[i - 1]]) {ok = false;}}
        check("rank order: most bound first", ok, 0, 0);
    }
    printf("failures=%d\n", nfail);
    return nfail ? 1 : 0;
}
