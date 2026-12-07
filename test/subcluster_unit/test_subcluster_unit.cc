/* Unit test (T-S1 to T-S7) for structure/subcluster: stars-only FOF, multiples, cluster search with unbinding, gas
   in the binding energy, properties. Synthetic sets with known answers. Units pc, km/s, Msun.
   Exit 0 only if every check passes. */
#define NUMDIMS 3
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <vector>
#include <algorithm>
#include "mesh/kernel.h"
#include "structure/hbt/hbt_unbind_core.h"
#include "structure/hbt/hbt_kernel_gizmo.h"
#include "structure/hbt/hbt_sfr_core.h"
#include "structure/subcluster/subcluster_search.h"
#include "structure/subcluster/subcluster_props.h"

static const double GN = 4.30091e-3;   /* pc (km/s)^2 / Msun */
static const double AU = 4.84813681e-6; /* pc */

static int nfail = 0;
static void check(const char *name, bool ok, double val, double bar)
{
    printf("%s %s (%.6g, bar %.6g)\n", ok ? "PASS" : "FAIL", name, val, bar);
    if(!ok) {nfail++;}
}

static uint64_t rng_state = 77202611;
static double rnd() {rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17; return (double)(rng_state >> 11) / 9007199254740992.0;}
static double gauss() {return sqrt(-2 * log(rnd() + 1e-300)) * cos(2 * M_PI * rnd());}

struct Set
{
    std::vector<double> pos, vel, mass, h, u;
    long n() const {return (long)mass.size();}
    hbt_particles view() const {hbt_particles q; q.pos = pos.data(); q.vel = vel.data(); q.mass = mass.data(); q.h = h.data(); q.utherm = u.data(); return q;}
    long add(const double *x, const double *v, double m, double hh)
    {
        for(int k = 0; k < 3; k++) {pos.push_back(x[k]); vel.push_back(v[k]);}
        mass.push_back(m); h.push_back(hh); u.push_back(0); return n() - 1;
    }
};

static void random_direction(double len, double *x)
{
    double z = 2 * rnd() - 1, phi = 2 * M_PI * rnd(), s = sqrt(1 - z * z);
    x[0] = len * s * cos(phi); x[1] = len * s * sin(phi); x[2] = len * z;
}

/* Plummer sphere of nstar stars of mass mstar, scale a, centre c, bulk velocity vc; speeds for total mass mvir (virial if mvir = nstar * mstar) times vfac */
static void add_plummer(Set &s, long nstar, double mstar, double a, double hh, const double *c, const double *vc, double mvir, double vfac)
{
    const double vs = sqrt(GN * mvir / a);
    for(long i = 0; i < nstar; i++)
    {
        double r; do {r = 1. / sqrt(pow(rnd() * 0.999 + 1e-10, -2. / 3.) - 1.);} while(r > 20);
        double q, g; do {q = rnd(); g = 0.1 * rnd();} while(g > q * q * pow(1 - q * q, 3.5));
        double x[3], v[3]; random_direction(a * r, x); random_direction(vfac * vs * q * sqrt(2.) * pow(1 + r * r, -0.25), v);
        for(int k = 0; k < 3; k++) {x[k] += c[k]; v[k] += vc[k];}
        s.add(x, v, mstar, hh);
    }
}

static std::vector<long> iota(long n, long first = 0) {std::vector<long> d(n); for(long i = 0; i < n; i++) {d[i] = first + i;} return d;}

static subcluster_catalogue search(const Set &s, const std::vector<long> &stars, const std::vector<long> &gas, const subcluster_params &sp, double box = 0)
{
    hbt_unbind_params up = hbt_unbind_params_default(); up.G = GN; up.box = box;
    subcluster_catalogue cat;
    subcluster_search(sp, up, hbt_tree_params_default(), s.view(), stars.data(), (long)stars.size(), gas.data(), (long)gas.size(), hbt_gizmo_pair_potential(), 0, cat);
    return cat;
}

/* members of cluster c with particle index in [lo, hi) */
static long count_in(const subcluster_catalogue &cat, long c, long lo, long hi)
{
    long k = 0; const long end = (c + 1 < cat.ncluster()) ? cat.member_offset[c + 1] : (long)cat.member.size();
    for(long j = cat.member_offset[c]; j < end; j++) {if(cat.member[j] >= lo && cat.member[j] < hi) {k++;}}
    return k;
}
static bool is_member(const subcluster_catalogue &cat, long p) {return std::find(cat.member.begin(), cat.member.end(), p) != cat.member.end();}
static double dist(const double *a, const double *b) {return sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]));}

int main()
{
    const double zero[3] = {0, 0, 0};
    subcluster_params def = subcluster_params_default(1.0);
    check("defaults: linking length 1 pc, minimum 10 stars", def.link_length == 1.0 && def.min_stars == 10, def.link_length, 1);
    check("defaults: softening taken from the particles (override off, 2.8 kernel radii per softening), Jacobi factor 3",
          def.star_softening_override == 0 ? (def.kernel_radius_per_softening == 2.8 ? def.jacobi_factor == 3.0 : false) : false, def.jacobi_factor, 3);
    check("defaults: multiples on, isolation 3, gas in the binding energy within 1 pc, softening 0.1 pc, per-pass minimum 1",
          def.find_multiples == 1 && def.multiple_isolation == 3.0 && def.gas_in_binding_energy == 1 && def.gas_attach_length == 1.0 && def.star_softening == 0.1 && def.unbind_min_removed == 1, 0, 0);

    { /* T-S1: FOF against brute force */
        Set s; const double ll = 0.4;
        for(int b = 0; b < 10; b++) {double c[3] = {30 * rnd(), 30 * rnd(), 30 * rnd()}; for(int i = 0; i < 200; i++) {double x[3] = {c[0] + 0.5 * gauss(), c[1] + 0.5 * gauss(), c[2] + 0.5 * gauss()}; s.add(x, zero, 1, 0);}}
        for(int i = 0; i < 1000; i++) {double x[3] = {30 * rnd(), 30 * rnd(), 30 * rnd()}; s.add(x, zero, 1, 0);}
        const long n = s.n();
        for(int variant = 0; variant < 2; variant++)
        {
            const double box = variant ? 100. : 0.;
            if(variant) {for(long i = 0; i < 3 * n; i++) {s.pos[i] += 95.; if(s.pos[i] >= box) {s.pos[i] -= box;}}}   /* across the periodic edge */
            std::vector<long> idx = iota(n), group, sizes;
            for(long i = n - 1; i > 0; i--) {std::swap(idx[i], idx[(long)(rnd() * (i + 1))]);}   /* list order differs from storage order */
            const long ng = subcluster_fof(s.pos.data(), idx.data(), n, box, ll, group, sizes);
            /* brute force: union-find over all pairs; compare through the smallest particle index of each group */
            std::vector<long> par(n); for(long i = 0; i < n; i++) {par[i] = i;}
            auto find = [&par](long a) {while(par[a] != a) {a = par[a];} return a;};
            for(long i = 0; i < n; i++) {for(long j = i + 1; j < n; j++)
            {
                double r2 = 0; for(int k = 0; k < 3; k++) {const double dx = hbt_nearest(s.pos[3 * i + k] - s.pos[3 * j + k], box); r2 += dx * dx;}
                if(r2 < ll * ll) {const long a = find(i), b = find(j); if(a != b) {par[std::max(a, b)] = std::min(a, b);}}
            }}
            std::vector<long> minidx(ng > 0 ? ng : 1, n); long bad = 0, nbrute = 0, total = 0;
            for(long i = 0; i < n; i++) {if(group[i] < 0 || group[i] >= ng) {bad++;} else if(idx[i] < minidx[group[i]]) {minidx[group[i]] = idx[i];}}
            for(long i = 0; i < n; i++) {if(group[i] >= 0 && group[i] < ng && minidx[group[i]] != find(idx[i])) {bad++;}}
            for(long i = 0; i < n; i++) {if(find(i) == i) {nbrute++;}}
            bool sorted = true; for(long g = 0; g < ng; g++) {total += sizes[g]; if(g > 0 && sizes[g] > sizes[g - 1]) {sorted = false;}}
            printf("FOF variant %d: %ld groups (brute force %ld), largest %ld\n", variant, ng, nbrute, ng > 0 ? sizes[0] : 0);
            check(variant ? "T-S1a periodic: particles in a different group than brute force" : "T-S1a particles in a different group than brute force", bad == 0 && ng == nbrute, bad, 0);
            check("T-S1a sizes sorted and complete", sorted && total == n && sizes[0] > 50, total, n);
        }
        Set p; double a[3] = {0, 0, 0}, b[3] = {0.999, 0, 0}, c[3] = {5, 0, 0}, d[3] = {5, 1.001, 0};
        p.add(a, zero, 1, 0); p.add(b, zero, 1, 0); p.add(c, zero, 1, 0); p.add(d, zero, 1, 0);
        std::vector<long> idx = iota(4), group, sizes; const long ng = subcluster_fof(p.pos.data(), idx.data(), 4, 0, 1.0, group, sizes);
        check("T-S1b pair at 0.999 l linked, pair at 1.001 l not", ng == 3 && group[0] == group[1] && group[2] != group[3], ng, 3);
        /* three points 33 apart in a period of 100: about the first they unwrap to 0, 33, -34, a span of 67 (two points alone never span half a period) */
        Set w; double e[3] = {1, 1, 1}, f[3] = {34, 1, 1}, g[3] = {67, 1, 1}; w.add(e, zero, 1, 0); w.add(f, zero, 1, 0); w.add(g, zero, 1, 0);
        std::vector<long> i3 = iota(3);
        check("T-S1 a set spanning more than half a period is refused (-1)", subcluster_fof(w.pos.data(), i3.data(), 3, 100., 1.0, group, sizes) == -1, 0, 0);
        check("T-S1 ... and accepted without a period (3 groups)", subcluster_fof(w.pos.data(), i3.data(), 3, 0., 1.0, group, sizes) == 3, 0, 0);
    }

    { /* T-S9 (review): the same host in comoving, wrapped coordinates with a = 0.1, and with the star list permuted: same clusters */
        Set s; double c2[3] = {12, 3, -4}, vc[3] = {5, -3, 2};
        add_plummer(s, 300, 1.0, 0.5, 0.28, zero, zero, 300., 1.0); add_plummer(s, 200, 1.0, 0.4, 0.28, c2, vc, 200., 1.0);
        for(int i = 0; i < 500; i++) {double x[3] = {40 * (rnd() - 0.5), 40 * (rnd() - 0.5), 40 * (rnd() - 0.5)}, v[3] = {12 * gauss(), 12 * gauss(), 12 * gauss()}; s.add(x, v, 1.0, 0.28);}
        add_plummer(s, 300, 0.5, 0.5, 0.2, zero, zero, 150., 0.0);   /* gas, indices 1000..1299 */
        const std::vector<long> stars = iota(1000), gas = iota(300, 1000);
        subcluster_catalogue ref = search(s, stars, gas, def);
        auto members_of = [](const subcluster_catalogue &cat) {std::vector<std::vector<long> > m; for(long c = 0; c < cat.ncluster(); c++) {const long end = (c + 1 < cat.ncluster()) ? cat.member_offset[c + 1] : (long)cat.member.size(); std::vector<long> v(cat.member.begin() + cat.member_offset[c], cat.member.begin() + end); std::sort(v.begin(), v.end()); m.push_back(v);} std::sort(m.begin(), m.end()); return m;};
        check("T-S9 reference: two clusters with gas counted", ref.ncluster() == 2 && ref.gas_mass[0] + ref.gas_mass[1] > 50, ref.ncluster(), 2);
        std::vector<long> perm = stars; for(long i = 999; i > 0; i--) {std::swap(perm[i], perm[(long)(rnd() * (i + 1))]);}
        subcluster_catalogue cp = search(s, perm, gas, def);
        bool same = (members_of(cp) == members_of(ref)) && cp.ncluster() == ref.ncluster();
        if(same) {for(long c = 0; c < ref.ncluster(); c++) {if(cp.nstar[c] != ref.nstar[c] || cp.rhalf[c] != ref.rhalf[c] || cp.sigma[c] != ref.sigma[c] || cp.member[cp.member_offset[c]] != ref.member[ref.member_offset[c]]) {same = false;}}}
        check("T-S9 permuted star list: same clusters in the same order, bit-identical radius and dispersion, same most-bound star", same, cp.ncluster(), ref.ncluster());
        /* comoving: x_c = x / a wrapped into a period of 3000, v_code = a v (fac_vel_to_phys = 1/a), h_c = h / a; physical parameters unchanged */
        const double a = 0.1, box = 3000.; Set t = s;
        for(long p = 0; p < t.n(); p++) {for(int k = 0; k < 3; k++) {double x = t.pos[3 * p + k] / a + 2990.; if(x >= box) {x -= box;} t.pos[3 * p + k] = x; t.vel[3 * p + k] *= a;} t.h[p] /= a;}
        hbt_unbind_params up = hbt_unbind_params_default(); up.G = GN; up.box = box; up.fac_comov_to_phys = a; up.fac_vel_to_phys = 1. / a;
        subcluster_catalogue cc;
        subcluster_search(def, up, hbt_tree_params_default(), t.view(), stars.data(), 1000, gas.data(), 300, hbt_gizmo_pair_potential(), 0, cc);
        bool samec = (members_of(cc) == members_of(ref));
        double dr = 0, ds = 0, dg = 0;
        if(samec) {for(long c = 0; c < ref.ncluster(); c++) {dr = std::max(dr, fabs(cc.rhalf[c] / ref.rhalf[c] - 1)); ds = std::max(ds, fabs(cc.sigma[c] / ref.sigma[c] - 1)); dg = std::max(dg, fabs(cc.gas_mass[c] - ref.gas_mass[c]));}}
        check("T-S9 comoving wrapped coordinates (a = 0.1): same members", samec, cc.ncluster(), ref.ncluster());
        check("T-S9 comoving: physical half-mass radius, dispersion and gas mass unchanged (relative)", samec && dr <= 1e-9 && ds <= 1e-9 && dg <= 1e-9, std::max(dr, ds), 1e-9);
    }

    { /* T-S10 (review): the external term of hbt_unbind_ext: potentials of the bound stars equal the direct sum over bound stars plus gas */
        Set s; add_plummer(s, 200, 1.0, 0.5, 0.28, zero, zero, 200., 1.0); add_plummer(s, 150, 2.0, 0.6, 0.2, zero, zero, 300., 0.0);
        const long ns = 200, ngas = 150, n = s.n();
        hbt_unbind_params par = hbt_unbind_params_default(); par.G = GN; par.min_removed_per_pass = 1; par.min_len = 2;
        hbt_direct_potential<hbt_gizmo_pair_potential> dir; dir.q = s.view(); dir.box = 0;
        std::vector<long> d = iota(ns), g = iota(ngas, ns), removed(ns); std::vector<double> pext(n, 0.), pot(n), energy(n), work(n), a1(n), a2(n);
        dir.sum(d.data(), ns, g.data(), ngas, pext.data());
        hbt_unbind_info info;
        const long nb = hbt_unbind_ext(par, s.view(), dir, pext.data(), d.data(), ns, pot.data(), energy.data(), removed.data(), work.data(), &info);
        dir.sum(d.data(), nb, d.data(), nb, a1.data()); dir.sum(d.data(), nb, g.data(), ngas, a2.data());
        double e = 0; for(long i = 0; i < nb; i++) {const double ref = GN * (a1[d[i]] + a2[d[i]]); e = std::max(e, fabs(pot[d[i]] / ref - 1));}
        check("T-S10 potential with the external term vs direct sum over bound stars and gas, max relative", nb > 150 && info.status == 0 && e <= 1e-12, e, 1e-12);
        const long nb0 = hbt_unbind(par, s.view(), dir, d.data(), nb, pot.data(), energy.data(), removed.data(), work.data(), &info);
        dir.sum(d.data(), nb0, d.data(), nb0, a1.data());
        double e0 = 0, shift = 0; for(long i = 0; i < nb0; i++) {e0 = std::max(e0, fabs(pot[d[i]] / (GN * a1[d[i]]) - 1)); shift = std::max(shift, fabs(a2[d[i]] / a1[d[i]]));}
        check("T-S10 control: without the term the potential is the stars' alone (the gas would change it by more than 10%)", e0 <= 1e-12 && shift > 0.1, shift, 0.1);
    }

    { /* T-S11 (review): softened stars: a 10 AU pair on a Keplerian orbit has positive energy under the softened pair potential and is no multiple */
        Set s; add_plummer(s, 200, 1.0, 0.5, 0.28, zero, zero, 200., 1.0);
        const double rb = 10 * AU, vb = sqrt(GN * 2.0 / rb);
        double x1[3] = {1 + 0.5 * rb, 0, 0}, x2[3] = {1 - 0.5 * rb, 0, 0}, v1[3] = {0, 0.5 * vb, 0}, v2[3] = {0, -0.5 * vb, 0};
        const long b1 = s.add(x1, v1, 1.0, 0.28), b2 = s.add(x2, v2, 1.0, 0.28);
        subcluster_catalogue cat = search(s, iota(s.n()), std::vector<long>(), def);
        bool row = false; for(size_t r = 0; r < cat.mult_a.size(); r++) {if(cat.mult_a[r] == b1 || cat.mult_b[r] == b1 || cat.mult_a[r] == b2 || cat.mult_b[r] == b2) {row = true;}}
        check("T-S11 softened kernel: the Keplerian 10 AU pair is not a multiple and both stars are removed (needs the KETJU pair rule)", cat.ncluster() == 1 && !row && !is_member(cat, b1) && !is_member(cat, b2), (double)cat.mult_a.size(), 0);
        /* the override gives every star the kernel radius kernel_radius_per_softening * star_softening: same result as setting it by hand */
        Set u = s; for(long p = 0; p < u.n(); p++) {u.h[p] = 0.0;}
        subcluster_params ov = def; ov.star_softening_override = 1;
        subcluster_catalogue co = search(u, iota(u.n()), std::vector<long>(), ov);
        check("T-S11 star softening override (0.1 pc x 2.8) equals kernel radii 0.28 given with the particles", co.ncluster() == 1 && cat.ncluster() == 1 && co.member == cat.member && fabs(co.sigma[0] / cat.sigma[0] - 1) <= 1e-12, co.ncluster() ? co.nstar[0] : 0, cat.ncluster() ? cat.nstar[0] : 0);
    }

    { /* T-S2: one cluster in a background */
        Set s; add_plummer(s, 500, 1.0, 0.5, 0.28, zero, zero, 500., 1.0);
        for(int i = 0; i < 2000; i++) {double x[3] = {40 * (rnd() - 0.5), 40 * (rnd() - 0.5), 40 * (rnd() - 0.5)}, v[3] = {20 / sqrt(3.) * gauss(), 20 / sqrt(3.) * gauss(), 20 / sqrt(3.) * gauss()}; s.add(x, v, 1.0, 0.28);}
        subcluster_catalogue cat = search(s, iota(2500), std::vector<long>(), def);
        printf("T-S2: %ld FOF groups, %ld candidates, %ld clusters, %ld dissolved\n", cat.nfof, cat.ncandidate, cat.ncluster(), cat.ndissolved);
        check("T-S2 exactly one cluster", cat.ncluster() == 1 && cat.status == 0, cat.ncluster(), 1);
        if(cat.ncluster() >= 1)
        {
            const long own = count_in(cat, 0, 0, 500), bg = count_in(cat, 0, 500, 2500);
            check("T-S2 Plummer stars recovered, fraction", own >= 450, own / 500., 0.9);
            check("T-S2 background stars among the members, fraction", bg <= 0.02 * cat.nstar[0], (double)bg / cat.nstar[0], 0.02);
            check("T-S2 member list consistent with the count", own + bg == cat.nstar[0], own + bg, cat.nstar[0]);
        }
    }

    { /* T-S3: hard binary and hierarchical triple in a cluster of unsoftened stars; T-S4: no runaway merging */
        Set s; add_plummer(s, 500, 1.0, 0.5, 0.0, zero, zero, 500., 1.0);
        subcluster_catalogue plain = search(s, iota(500), std::vector<long>(), def);
        check("T-S4 cluster of single stars found", plain.ncluster() == 1, plain.ncluster(), 1);
        if(plain.ncluster() == 1) {check("T-S4 stars in chance multiples, fraction of the cluster", 2 * plain.nmultiple[0] <= 25, 2. * plain.nmultiple[0] / 500., 0.05);}
        /* binary: 10 AU, circular, centre of mass at (1, 0, 0) at rest */
        const double rb = 10 * AU, vb = sqrt(GN * 2.0 / rb);
        double x1[3] = {1 + 0.5 * rb, 0, 0}, x2[3] = {1 - 0.5 * rb, 0, 0}, v1[3] = {0, 0.5 * vb, 0}, v2[3] = {0, -0.5 * vb, 0};
        const long b1 = s.add(x1, v1, 1.0, 0.0), b2 = s.add(x2, v2, 1.0, 0.0);
        /* triple: inner 10 AU binary at (-1, 0, 0), third star at 500 AU on a circular orbit about it */
        const double ro = 500 * AU, vo = sqrt(GN * 3.0 / ro);
        double y1[3] = {-1 + 0.5 * rb, 0, 0}, y2[3] = {-1 - 0.5 * rb, 0, 0}, y3[3] = {-1, ro * 2. / 3., 0}, w1[3] = {vo / 3., 0, 0.5 * vb}, w2[3] = {vo / 3., 0, -0.5 * vb}, w3[3] = {-vo * 2. / 3., 0, 0};
        y1[1] = y2[1] = -ro / 3.;
        const long t1 = s.add(y1, w1, 1.0, 0.0), t2 = s.add(y2, w2, 1.0, 0.0), t3 = s.add(y3, w3, 1.0, 0.0);
        subcluster_catalogue cat = search(s, iota(s.n()), std::vector<long>(), def);
        check("T-S3 one cluster", cat.ncluster() == 1, cat.ncluster(), 1);
        long rowb = -1, rowi = -1, rowo = -1;
        for(size_t r = 0; r < cat.mult_a.size(); r++)
        {
            const long a = cat.mult_a[r], b = cat.mult_b[r];
            if((a == b1 && b == b2) || (a == b2 && b == b1)) {rowb = (long)r;}
            if((a == t1 && b == t2) || (a == t2 && b == t1)) {rowi = (long)r;}
        }
        for(size_t r = 0; r < cat.mult_a.size(); r++)
        {
            const long a = cat.mult_a[r], b = cat.mult_b[r];
            if(rowi >= 0 && ((a == -(rowi + 1) && b == t3) || (b == -(rowi + 1) && a == t3))) {rowo = (long)r;}
        }
        check("T-S3 binary found as a multiple", rowb >= 0, rowb, 0);
        if(rowb >= 0)
        {
            const double Eb = -GN / (2 * rb);
            check("T-S3 binary energy vs analytic, relative", fabs(cat.mult_ebind[rowb] / Eb - 1) <= 1e-6, fabs(cat.mult_ebind[rowb] / Eb - 1), 1e-6);
            check("T-S3 binary semi-major axis vs analytic, relative", fabs(cat.mult_sma[rowb] / rb - 1) <= 1e-6, fabs(cat.mult_sma[rowb] / rb - 1), 1e-6);
            check("T-S3 binary eccentricity", cat.mult_ecc[rowb] <= 1e-6, cat.mult_ecc[rowb], 1e-6);
        }
        check("T-S3 both binary stars are members", is_member(cat, b1) && is_member(cat, b2), 0, 0);
        check("T-S3 triple: inner row, then an outer row that refers to it", rowi >= 0 && rowo > rowi, rowo, rowi);
        if(rowo >= 0)
        {
            const double Eo = -GN * 2.0 / (2 * ro);
            check("T-S3 outer orbit energy vs analytic (2 Msun + 1 Msun at 500 AU), relative", fabs(cat.mult_ebind[rowo] / Eo - 1) <= 1e-6, fabs(cat.mult_ebind[rowo] / Eo - 1), 1e-6);
        }
        check("T-S3 all three stars of the triple are members", is_member(cat, t1) && is_member(cat, t2) && is_member(cat, t3), 0, 0);
        if(cat.ncluster() == 1) {check("T-S3 with multiples: cluster centre within 0.3 pc of the true centre", dist(&cat.pos[0], zero) <= 0.3, dist(&cat.pos[0], zero), 0.3);}
        subcluster_params off = def; off.find_multiples = 0;
        subcluster_catalogue c0 = search(s, iota(s.n()), std::vector<long>(), off);
        check("T-S3 without multiples: no table rows, binary stars still members (consistent pair potential)", c0.mult_a.empty() && is_member(c0, b1) && is_member(c0, b2), (double)c0.mult_a.size(), 0);
        check("T-S3 control without multiples: the centre sits on a tight system (more than 0.9 pc off)", c0.ncluster() == 1 ? dist(&c0.pos[0], zero) > 0.9 : false, c0.ncluster() == 1 ? dist(&c0.pos[0], zero) : -1., 0.9);
    }

    { /* T-S5: gas in the binding energy */
        Set s; add_plummer(s, 300, 1.0, 0.5, 0.28, zero, zero, 300., 1.6);   /* kinetic energy 2.56 x virial: unbound without the gas, bound within three times the mass */
        add_plummer(s, 600, 1.0, 0.5, 0.2, zero, zero, 600., 0.0);   /* gas cells, indices 300..899 */
        subcluster_params nogas = def; nogas.gas_in_binding_energy = 0;
        subcluster_catalogue cg = search(s, iota(300), iota(600, 300), def), cn = search(s, iota(300), iota(600, 300), nogas);
        const long mg = cg.ncluster() ? cg.nstar[0] : 0, mn = cn.ncluster() ? cn.nstar[0] : 0;
        printf("T-S5: members with gas %ld, without gas %ld; gas mass counted %g\n", mg, mn, cg.ncluster() ? cg.gas_mass[0] : 0.);
        check("T-S5 with gas: stars bound, fraction", mg >= 270, mg / 300., 0.9);
        check("T-S5 without gas: at least 10 percentage points fewer", mn <= mg - 30, mn / 300., (mg - 30) / 300.);
        bool gasmember = false; for(long p : cg.member) {if(p >= 300) {gasmember = true;}}
        check("T-S5 no gas cell is a member; gas mass counted is positive", !gasmember && cg.ncluster() == 1 && cg.gas_mass[0] > 300, cg.ncluster() ? cg.gas_mass[0] : 0, 300);
    }

    { /* T-S6: properties */
        Set s; add_plummer(s, 2000, 1.0, 0.5, 0.028, zero, zero, 2000., 1.0);
        subcluster_catalogue cat = search(s, iota(2000), std::vector<long>(), def);
        check("T-S6 one cluster", cat.ncluster() == 1, cat.ncluster(), 1);
        if(cat.ncluster() == 1)
        {
            double msum = 0; for(long p : cat.member) {msum += s.mass[p];}
            const double sig = sqrt(3 * M_PI / 32 * GN * 2000. / 0.5);
            printf("T-S6: %ld members, r_half %.4f pc (Plummer 1.305 a = %.4f), sigma %.4f km/s (Plummer %.4f)\n", cat.nstar[0], cat.rhalf[0], 1.305 * 0.5, cat.sigma[0], sig);
            check("T-S6 stellar mass equals the sum over members", cat.mass[0] == msum, cat.mass[0], msum);
            check("T-S6 half-mass radius vs 1.305 a, relative", fabs(cat.rhalf[0] / (1.305 * 0.5) - 1) <= 0.10, fabs(cat.rhalf[0] / (1.305 * 0.5) - 1), 0.10);
            check("T-S6 velocity dispersion vs sqrt(3 pi/32 G M/a), relative", fabs(cat.sigma[0] / sig - 1) <= 0.10, fabs(cat.sigma[0] / sig - 1), 0.10);
            const long lst[3] = {0, 1, 2}; const double c0[3] = {s.pos[0], s.pos[1], s.pos[2]};
            check("T-S6 enclosed mass: particle at the centre counted, radius 0", subcluster_enclosed_mass(s.view(), lst, 3, c0, 0, 0.) == 1.0, 0, 0);
        }
        check("T-S6 Jacobi radius formula", fabs(subcluster_jacobi_radius(1000., 100., 1e6, 3.) - 100. * cbrt(1000. / 3e6)) < 1e-12 ? subcluster_jacobi_radius(1000., 100., 0., 3.) == 0 : false, subcluster_jacobi_radius(1000., 100., 1e6, 3.), 100. * cbrt(1000. / 3e6));
    }

    { /* T-S7: two equal clusters at increasing separation */
        const double sep[6] = {0, 2, 5, 10, 20, 40}; long nprev = 0; bool mono = true;
        for(int k = 0; k < 6; k++)
        {
            Set s; double c2[3] = {sep[k], 0, 0};
            add_plummer(s, 300, 1.0, 0.5, 0.28, zero, zero, 300., 1.0); add_plummer(s, 300, 1.0, 0.5, 0.28, c2, zero, 300., 1.0);
            subcluster_catalogue cat = search(s, iota(600), std::vector<long>(), def);
            printf("T-S7 separation %4.0f pc: %ld clusters:", sep[k], cat.ncluster());
            for(long c = 0; c < cat.ncluster(); c++) {printf(" [N %ld: %ld of A, %ld of B, r_half %.2f pc, sigma %.2f km/s]", cat.nstar[c], count_in(cat, c, 0, 300), count_in(cat, c, 300, 600), cat.rhalf[c], cat.sigma[c]);}
            printf("\n");
            if(cat.ncluster() < nprev) {mono = false;}
            nprev = cat.ncluster();
            if(k == 0) {check("T-S7 separation 0: one cluster", cat.ncluster() == 1, cat.ncluster(), 1);}
            if(k >= 4)
            {
                bool ok = (cat.ncluster() == 2);
                if(ok) {for(long c = 0; c < 2; c++) {const long a = count_in(cat, c, 0, 300), b = count_in(cat, c, 300, 600); if(!((a >= 270 && b == 0) || (b >= 270 && a == 0))) {ok = false;}}}
                check(k == 4 ? "T-S7 separation 20 pc: two clusters, each >= 90% of its own stars, none of the other" : "T-S7 separation 40 pc: two clusters, each >= 90% of its own stars, none of the other", ok, cat.ncluster(), 2);
            }
        }
        check("T-S7 number of clusters never decreases with separation", mono, 0, 0);
    }
    { /* T-S12 (STL-372): a cluster the subhalo finder cut in two: 300 stars, 180 of them in a subhalo of their own (3), 120 left in the main subhalo (0) */
        Set s; add_plummer(s, 300, 1.0, 0.3, 0.28, zero, zero, 300., 0.8);
        std::vector<long long> sub(300); std::vector<long> a, b;
        for(long i = 0; i < 300; i++) {sub[i] = (i < 180) ? 3 : 0; if(i < 180) {a.push_back(i);} else {b.push_back(i);}}
        subcluster_catalogue whole = search(s, iota(300), std::vector<long>(), def), pa = search(s, a, std::vector<long>(), def), pb = search(s, b, std::vector<long>(), def);
        check("T-S12 search over the whole group: one cluster", whole.ncluster() == 1, whole.ncluster(), 1);
        check("T-S12 control: searched host by host the same stars give two entries", pa.ncluster() + pb.ncluster() == 2, pa.ncluster() + pb.ncluster(), 2);
        if(whole.ncluster() == 1)
        {
            check("T-S12 the whole cluster keeps at least 90% of the stars", whole.nstar[0] >= 270, whole.nstar[0], 270);
            check("T-S12 host = subhalo with most member mass (3)", subcluster_majority_host(whole.member.data(), whole.nstar[0], s.mass.data(), sub.data()) == 3, 0, 0);
        }
        /* the rule itself, on hand-written members: masses per host */
        const double m[8] = {1, 1, 1, 3, 2, 2, 0.5, 0.5}; const long all8[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        const long long s1[8] = {7, 7, 7, 2, -1, -1, 5, 5};      /* 7: 3, 2: 3, none: 4, 5: 1  -> none */
        check("T-S12 most mass bound to no subhalo: host -1", subcluster_majority_host(all8, 8, m, s1) == -1, 0, 0);
        const long long s2[8] = {7, 7, 7, 2, 5, 5, 9, 9};        /* 7: 3 (three stars), 2: 3, 5: 4 (two stars), 9: 1 -> 5 */
        check("T-S12 mass decides, not the star count (5)", subcluster_majority_host(all8, 8, m, s2) == 5, 0, 0);
        const long long s3[8] = {7, 7, 7, 2, 9, 9, 4, 4};        /* 7: 3, 2: 3, 9: 4 ... 9 wins; without the last four: tie 7 / 2 -> 2 */
        check("T-S12 equal mass: the lower subhalo number (2)", subcluster_majority_host(all8, 4, m, s3) == 2, 0, 0);
        const long long s4[8] = {-1, -1, -1, 6, 0, 0, 0, 0};     /* first four: none 3, 6: 3 -> the subhalo */
        check("T-S12 equal mass of a subhalo and of the unbound stars: the subhalo (6)", subcluster_majority_host(all8, 4, m, s4) == 6, 0, 0);
        const long rev[4] = {3, 2, 1, 0};
        check("T-S12 the member order does not matter", subcluster_majority_host(rev, 4, m, s3) == 2 && subcluster_majority_host(rev, 4, m, s4) == 6, 0, 0);
        const double mf[5] = {0.1, 0.2, 0.3, 0.6, 1e-3}; const long long sf[5] = {8, 8, 8, 4, 4}; const long o1[4] = {0, 1, 2, 3}, o2[4] = {2, 0, 3, 1}, o3[4] = {3, 2, 1, 0};   /* 0.1 + 0.2 + 0.3 against 0.6: the sum depends on the order unless it is fixed */
        const long long r1 = subcluster_majority_host(o1, 4, mf, sf);
        check("T-S12 sums that are not exact: the same host for every member order", r1 == subcluster_majority_host(o2, 4, mf, sf) && r1 == subcluster_majority_host(o3, 4, mf, sf), (double)r1, (double)r1);
        const double m3[3] = {2, 2, 2}; const long long s5[3] = {-1, 9, 4}; const long o5[3] = {0, 1, 2};
        check("T-S12 three equal shares (unbound, 9, 4): the lower subhalo number (4)", subcluster_majority_host(o5, 3, m3, s5) == 4, 0, 0);
        check("T-S12 no member: -1", subcluster_majority_host(all8, 0, m, s3) == -1, 0, 0);
    }
    { /* T-S13 (KETJU force law): pair kernel with chains, direct sum and tree */
        const hbt_gizmo_pair_potential phi{};
        Set k; const double xa[3] = {0, 0, 0}, xb[3] = {0.1, 0, 0}, xc[3] = {0, 0.1, 0}, xd[3] = {0, 0, 0.1};
        k.add(xa, zero, 1, 1.0); k.add(xb, zero, 1, 1.0); k.add(xc, zero, 1, 1.0); k.add(xd, zero, 1, 1.0);
        const long long kc[4] = {5, 5, 7, 0}; hbt_particles q = k.view(); const long src1[1] = {1}, src2[1] = {2}, src3[1] = {3};
        const double soft = phi(0.1, 1.0), newton = phi(0.1, 0.);
        check("T-S13 without chain numbers every pair is softened", hbt_potential_row(0, src1, 1, q, 0., phi) == soft, soft, soft);
        q.chain = kc;
        check("T-S13 two stars of one chain: unsoftened (-1/r)", hbt_potential_row(0, src1, 1, q, 0., phi) == newton && fabs(newton + 10.) < 1e-12 && soft > newton, newton, -10);
        const double soft2 = phi(sqrt(0.1 * 0.1 + 0.1 * 0.1), 1.0);   /* stars 2 and 3 are sqrt(2) x 0.1 from star 1 */
        check("T-S13 stars of two different chains: softened", hbt_potential_row(0, src2, 1, q, 0., phi) == soft && hbt_potential_row(2, src1, 1, q, 0., phi) == soft2, 0, 0);
        check("T-S13 a chain star and a star in no chain: softened", hbt_potential_row(0, src3, 1, q, 0., phi) == soft && hbt_potential_row(3, src1, 1, q, 0., phi) == soft2, 0, 0);
        /* tree against direct sum with chains: 4000 stars in clumps, kernel radius 0.5, chains of 2 to 6 neighbours and close pairs of different chains */
        Set t; std::vector<long long> tc;
        for(int c = 0; c < 800; c++)
        {
            const double cx[3] = {20 * rnd(), 20 * rnd(), 20 * rnd()}; const int nmem = 2 + (int)(5 * rnd());
            for(int j = 0; j < 5; j++) {double x[3]; random_direction(0.2 * rnd(), x); for(int d = 0; d < 3; d++) {x[d] += cx[d];} t.add(x, zero, 0.5 + rnd(), 0.5); tc.push_back(j < nmem ? (j < 3 ? 1000 + c : 5000 + c) : 0);}
        }
        hbt_particles tq = t.view(); tq.chain = tc.data(); std::vector<long> all = iota(t.n()); std::vector<double> pd(t.n()), pt(t.n()), pn(t.n());
        hbt_direct_potential<hbt_gizmo_pair_potential> dir; dir.q = tq; dir.box = 0; dir.phi = phi; dir.sum(all.data(), t.n(), all.data(), t.n(), pd.data());
        hbt_tree_params tp = hbt_tree_params_default(); tp.direct_below = 10; tp.theta = 0.;   /* everything opened: exact */
        hbt_tree_potential<hbt_gizmo_pair_potential> tr; tr.q = tq; tr.box = 0; tr.phi = phi; tr.par = tp; tr.sum(all.data(), t.n(), all.data(), t.n(), pt.data());
        hbt_particles nq = t.view(); dir.q = nq; dir.sum(all.data(), t.n(), all.data(), t.n(), pn.data());
        double worst = 0, effect = 0; for(long i = 0; i < t.n(); i++) {worst = std::max(worst, fabs(pt[i] / pd[i] - 1)); effect = std::max(effect, fabs(pn[i] / pd[i] - 1));}
        check("T-S13 tree = direct sum with chain numbers (everything opened), largest relative difference", worst <= 1e-12, worst, 1e-12);
        tp.theta = 0.5; tr.par = tp; tr.sum(all.data(), t.n(), all.data(), t.n(), pt.data()); worst = 0; for(long i = 0; i < t.n(); i++) {worst = std::max(worst, fabs(pt[i] / pd[i] - 1));}
        check("T-S13 tree at theta 0.5 with chain numbers: error as without (below 1%)", worst <= 1e-2, worst, 1e-2);
        check("T-S13 control: ignoring the chains changes the potential by up to", effect > 0.1, effect, 0.1);
    }
    { /* T-S13b: a compact cluster with hard binaries below the softening: 60 circular 1 + 1 Msun binaries of 30 AU and 80 single stars, softening 0.1 pc (kernel 0.28 pc),
         Plummer scale 0.3 pc; orbital speed of a binary star 3.9 km/s, escape speed of the cluster about 2.4 km/s. The same set unbound both ways. */
        Set c; add_plummer(c, 140, 1.0, 0.3, 0.28, zero, zero, 200., 1.0);
        Set s; std::vector<long long> chain; const double sep = 30. / 206264.806, vb = sqrt(GN * 2. / sep);
        for(long i = 0; i < 140; i++)
        {
            const double *x = c.pos.data() + 3 * i, *v = c.vel.data() + 3 * i;
            if(i >= 60) {s.add(x, v, 1.0, 0.28); chain.push_back(0); continue;}
            double d[3], r[3], e[3]; random_direction(1., d); random_direction(1., r);
            e[0] = d[1] * r[2] - d[2] * r[1]; e[1] = d[2] * r[0] - d[0] * r[2]; e[2] = d[0] * r[1] - d[1] * r[0];
            const double en = sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
            for(int sgn = -1; sgn <= 1; sgn += 2)
            {
                double xs[3], vs[3]; for(int k = 0; k < 3; k++) {xs[k] = x[k] + sgn * 0.5 * sep * d[k]; vs[k] = v[k] + sgn * 0.5 * vb * e[k] / en;}
                s.add(xs, vs, 1.0, 0.28); chain.push_back(100 + i);
            }
        }
        /* stars 0..119: the binaries (pairs 2j, 2j + 1), 120..199: singles */
        hbt_unbind_params up = hbt_unbind_params_default(); up.G = GN;
        std::vector<long> stars = iota(200), nogas;
        subcluster_catalogue soft, aware; hbt_particles qs = s.view(), qa = s.view(); qa.chain = chain.data();
        subcluster_search(def, up, hbt_tree_params_default(), qs, stars.data(), 200, nogas.data(), 0, hbt_gizmo_pair_potential(), 0, soft);
        subcluster_search(def, up, hbt_tree_params_default(), qa, stars.data(), 200, nogas.data(), 0, hbt_gizmo_pair_potential(), 0, aware);
        const long ns = soft.ncluster() ? soft.nstar[0] : 0, na = aware.ncluster() ? aware.nstar[0] : 0, bs = soft.ncluster() ? count_in(soft, 0, 0, 120) : 0, ba = aware.ncluster() ? count_in(aware, 0, 0, 120) : 0;
        printf("T-S13b: softened throughout: %ld clusters, %ld stars (%ld binary stars), %ld multiples; force law of the run: %ld clusters, %ld stars (%ld binary stars), %ld multiples\n",
               soft.ncluster(), ns, bs, (long)soft.mult_a.size(), aware.ncluster(), na, ba, (long)aware.mult_a.size());
        check("T-S13b force law of the run: one cluster with at least 95% of the 200 stars", aware.ncluster() == 1 && na >= 190, na, 190);
        check("T-S13b ... with at least 58 of the 60 binaries as multiples", (long)aware.mult_a.size() >= 58 && ba >= 116, aware.mult_a.size(), 58);
        double smed = 0; {std::vector<double> a(aware.mult_sma); if(!a.empty()) {std::sort(a.begin(), a.end()); smed = a[a.size() / 2];}}
        check("T-S13b ... their semi-major axis: median within 2% of 30 AU", fabs(smed / sep - 1) <= 0.02, smed / sep, 1);
        check("T-S13b softened throughout: no binary star is bound and no multiple is found", bs == 0 && soft.mult_a.empty(), bs, 0);
        check("T-S13b softened throughout: the cluster is lost or has at most the 80 single stars", ns <= 80, ns, 80);
    }
    { /* T-P1: cluster properties on sets with known answers (G = GN, lengths pc, velocities km/s) */
        const hbt_gizmo_pair_potential phi{}; hbt_unbind_params up = hbt_unbind_params_default(); up.G = GN; const hbt_tree_params tp = hbt_tree_params_default();
        /* (a) two stars, unsoftened: 3 and 1 Msun, 2 pc apart on the x axis, moving +-y */
        Set b; const double x1[3] = {0.5, 0, 0}, x2[3] = {-1.5, 0, 0}, v1[3] = {0, 1, 0}, v2[3] = {0, -3, 0};
        b.add(x1, v1, 3, 0.); b.add(x2, v2, 1, 0.);
        subcluster_props P; const long m2[2] = {0, 1};
        subcluster_properties(up, tp, b.view(), m2, 2, zero, NULL, 1000, phi, P);
        check("T-P1a two bodies: kinetic energy 3 * 1 / 2 + 1 * 9 / 2 = 6", fabs(P.ekin - 6.) <= 1e-12, P.ekin, 6);
        check("T-P1a potential energy -G 3 * 1 / 2", fabs(P.epot / (-GN * 1.5) - 1) <= 1e-12, P.epot, -GN * 1.5);
        check("T-P1a angular momentum about the centre of mass along +z: mu r v = 0.75 * 2 * 4 = 6", fabs(P.L[2] - 6.) <= 1e-12 && fabs(P.L[0]) + fabs(P.L[1]) <= 1e-12 && fabs(P.axis[2] - 1) <= 1e-12, P.L[2], 6);
        check("T-P1a centre of mass at the origin and at rest", fabs(P.xcom[0]) + fabs(P.vcom[1]) <= 1e-12, P.xcom[0], 0);
        check("T-P1a rotation velocity: (3 * 1 + 1 * 3) / 4 = 1.5", fabs(P.vrot - 1.5) <= 1e-12, P.vrot, 1.5);
        /* (b) six equal stars on the axes at +-4, +-2, +-1: second moments 32/6, 8/6, 2/6 */
        Set c6; const double ax[3] = {4, 2, 1};
        for(int k = 0; k < 3; k++) {for(int sg = -1; sg <= 1; sg += 2) {double x[3] = {0, 0, 0}; x[k] = sg * ax[k]; c6.add(x, zero, 1, 0.);}}
        const long m6[6] = {0, 1, 2, 3, 4, 5};
        subcluster_properties(up, tp, c6.view(), m6, 6, zero, NULL, 1000, phi, P);
        check("T-P1b axis ratios of the cross: b/a = 1/2, c/a = 1/4, ellipticity 3/4", fabs(P.axis_b - 0.5) <= 1e-12 && fabs(P.axis_c - 0.25) <= 1e-12 && fabs(P.ellipticity - 0.75) <= 1e-12, P.axis_b, 0.5);
        check("T-P1b half-mass radius 3D: the third star in distance (2)", P.rhalf == 2., P.rhalf, 2);
        /* projected distances: along x (0, 0, 2, 2, 1, 1), along y (4, 4, 0, 0, 1, 1), along z (4, 4, 2, 2, 0, 0); the third in order: 1, 1, 2 */
        check("T-P1b projected along x, y, z: 1, 1, 2 (the third star in projected distance); reff = 4/3", P.rhalf_proj[0] == 1. && P.rhalf_proj[1] == 1. && P.rhalf_proj[2] == 2. && fabs(P.reff - 4. / 3.) <= 1e-12, P.reff, 4. / 3.);
        check("T-P1b surface density inside reff: 3 / (pi reff^2); half-mass density 3 / (4 pi / 3 * 8)", fabs(P.sigma_eff / (3. / (M_PI * 16. / 9.)) - 1) <= 1e-12 && fabs(P.rho_half / (3. / (4. * M_PI / 3. * 8.)) - 1) <= 1e-12, P.sigma_eff, 3. / (M_PI * 16. / 9.));
        /* the same cross rotated about z by 30 degrees and shifted: the same ratios */
        Set r6; const double cs = cos(M_PI / 6), sn = sin(M_PI / 6), sh[3] = {10, -3, 7};
        for(long i = 0; i < 6; i++) {const double *x = c6.pos.data() + 3 * i; double y[3] = {cs * x[0] - sn * x[1] + sh[0], sn * x[0] + cs * x[1] + sh[1], x[2] + sh[2]}; r6.add(y, zero, 1, 0.);}
        subcluster_properties(up, tp, r6.view(), m6, 6, sh, NULL, 1000, phi, P);
        check("T-P1b rotated and shifted: the same axis ratios", fabs(P.axis_b - 0.5) <= 1e-12 && fabs(P.axis_c - 0.25) <= 1e-12, P.axis_b, 0.5);
        /* (c) rigid rotation about z with Omega = 0.7 of 250 random stars in a sphere and their mirror images in z (then sum m x z = 0 and L is along z), no random
           motion: v_rot = Omega <m R> / <m>, L = Omega sum m R^2, sigma from the rotation only */
        Set rot; double sR = 0, sR2 = 0, sm = 0, cm[3] = {0, 0, 0};
        for(int i = 0; i < 250; i++)
        {
            double x[3]; random_direction(2. * pow(rnd(), 1. / 3.), x); const double mm = 0.5 + rnd(), v[3] = {-0.7 * x[1], 0.7 * x[0], 0};
            for(int tw = 0; tw < 2; tw++) {rot.add(x, v, mm, 0.3); for(int k = 0; k < 3; k++) {cm[k] += mm * x[k];} sm += mm; x[2] = -x[2];}
        }
        for(int k = 0; k < 3; k++) {cm[k] /= sm;}
        for(int i = 0; i < 500; i++) {const double X = rot.pos[3 * i] - cm[0], Y = rot.pos[3 * i + 1] - cm[1]; sR += rot.mass[i] * sqrt(X * X + Y * Y); sR2 += rot.mass[i] * (X * X + Y * Y);}
        std::vector<long> m500 = iota(500);
        subcluster_properties(up, tp, rot.view(), m500.data(), 500, zero, NULL, 1000, phi, P);
        check("T-P1c rigid rotation: rotation axis +z", fabs(P.axis[2] - 1) <= 1e-9, P.axis[2], 1);
        check("T-P1c L_z = Omega sum m R^2 about the centre of mass", fabs(P.L[2] / (0.7 * sR2) - 1) <= 1e-9, P.L[2], 0.7 * sR2);
        check("T-P1c rotation velocity = Omega <R>", fabs(P.vrot / (0.7 * sR / sm) - 1) <= 1e-9, P.vrot, 0.7 * sR / sm);
        check("T-P1c specific angular momentum = |L| / M; v/sigma = vrot / sigma1d", fabs(P.jspec / (0.7 * sR2 / sm) - 1) <= 1e-9 && fabs(P.vrot_over_sigma - P.vrot / P.sigma1d) <= 1e-12 && P.vrot_over_sigma > 1, P.vrot_over_sigma, 1);
        /* (d) a virial Plummer sphere of 20000 stars, scale 1 pc, small softening: analytic radii and energies */
        Set pl; add_plummer(pl, 20000, 1.0, 1.0, 0.01, zero, zero, 20000., 1.0);
        std::vector<long> mp = iota(20000); std::vector<double> ages(20000); for(long i = 0; i < 20000; i++) {ages[i] = (double)((i * 7919) % 20000);}
        subcluster_properties(up, tp, pl.view(), mp.data(), 20000, zero, ages.data(), 20000, phi, P);
        const double Mp = 20000., Wp = -3. * M_PI / 32. * GN * Mp * Mp;
        printf("T-P1d Plummer: rhalf %.4f (1.305), projected %.4f %.4f %.4f (1), Q %.4f (0.5), W / analytic %.4f, rcore %.4f, rho_core / rho_0 %.4f, sigma1d %.4f, trelax %.4g, tcross %.4g\n",
               P.rhalf, P.rhalf_proj[0], P.rhalf_proj[1], P.rhalf_proj[2], P.virial, P.epot / Wp, P.rcore, P.rho_core / (3. * Mp / (4. * M_PI)), P.sigma1d, P.trelax, P.tcross);
        check("T-P1d Plummer: 3D half-mass radius within 3% of 1.3048 a", fabs(P.rhalf / 1.3048 - 1) <= 0.03, P.rhalf, 1.3048);
        check("T-P1d projected half-mass radius within 3% of a on every axis", fabs(P.rhalf_proj[0] - 1) <= 0.03 && fabs(P.rhalf_proj[1] - 1) <= 0.03 && fabs(P.rhalf_proj[2] - 1) <= 0.03, P.reff, 1);
        check("T-P1d potential energy within 3% of -3 pi G M^2 / (32 a)", fabs(P.epot / Wp - 1) <= 0.03, P.epot / Wp, 1);
        check("T-P1d virial ratio within 5% of 0.5", fabs(P.virial - 0.5) <= 0.025, P.virial, 0.5);
        check("T-P1d sphere: axis ratios above 0.95, v/sigma below 0.05", P.axis_c > 0.95 && fabs(P.vrot_over_sigma) < 0.05, P.axis_c, 1);
        /* density-squared weighting of a Plummer sphere: rcore = sqrt(0.3) a = 0.548 a, rho_core = 0.463 rho_0; the estimate from 6 neighbours is noisy and biased high in the density */
        check("T-P1d core radius between 0.45 a and 0.70 a (analytic 0.548), core density between 0.35 and 0.9 of the central density (analytic 0.463)", P.core_done == 1 && P.rcore > 0.45 && P.rcore < 0.70 && P.rho_core > 0.35 * 3. * Mp / (4. * M_PI) && P.rho_core < 0.9 * 3. * Mp / (4. * M_PI), P.rcore, 0.548);
        check("T-P1d relaxation time = 0.138 sqrt(N) rhalf^1.5 / (sqrt(G mbar) ln(0.11 N)); crossing time = rhalf / sigma3d",
              fabs(P.trelax / (0.138 * sqrt(20000.) * pow(P.rhalf, 1.5) / (sqrt(GN) * log(2200.))) - 1) <= 1e-12 && fabs(P.tcross * P.sigma3d / P.rhalf - 1) <= 1e-12, P.trelax, 0);
        check("T-P1d age percentiles of the ages 0..19999 (member at f (n - 1) + 0.5): 2000, 10000, 17999", P.age_p10 == 2000. && P.age_p50 == 10000. && P.age_p90 == 17999., P.age_p90, 17999);
        /* core against a plain re-computation (sort of all distances) on 300 stars of the sphere */
        std::vector<long> m300 = iota(300); subcluster_properties(up, tp, pl.view(), m300.data(), 300, zero, NULL, 1000, phi, P);
        double srho = 0, srho2 = 0, xd[3] = {0, 0, 0}, sr = 0; std::vector<double> rho(300);
        for(int i = 0; i < 300; i++) {std::vector<double> d; for(int j = 0; j < 300; j++) {if(j != i) {d.push_back(dist(pl.pos.data() + 3 * i, pl.pos.data() + 3 * j));}} std::sort(d.begin(), d.end()); rho[i] = 5. / (4. * M_PI / 3. * d[5] * d[5] * d[5]); srho += rho[i]; srho2 += rho[i] * rho[i]; for(int k = 0; k < 3; k++) {xd[k] += rho[i] * pl.pos[3 * i + k];}}
        for(int k = 0; k < 3; k++) {xd[k] /= srho;}
        for(int i = 0; i < 300; i++) {const double dd = dist(pl.pos.data() + 3 * i, xd); sr += rho[i] * rho[i] * dd * dd;}
        check("T-P1e core radius and density = plain re-computation with sorted distances (300 stars)", fabs(P.rcore / sqrt(sr / srho2) - 1) <= 1e-10 && fabs(P.rho_core / (srho2 / srho) - 1) <= 1e-10, P.rcore, sqrt(sr / srho2));
        subcluster_properties(up, tp, pl.view(), m300.data(), 300, zero, NULL, 100, phi, P);
        check("T-P1e above the size limit the core is not computed", P.core_done == 0 && P.rcore == 0, P.core_done, 0);
        /* comoving input: a = 0.25, positions x / a, velocities a v: the same physical results */
        Set cmv; for(long i = 0; i < 300; i++) {double x[3], v[3]; for(int k = 0; k < 3; k++) {x[k] = pl.pos[3 * i + k] / 0.25; v[k] = pl.vel[3 * i + k] * 0.25;} cmv.add(x, v, pl.mass[i], pl.h[i] / 0.25);}
        hbt_unbind_params uc = up; uc.fac_comov_to_phys = 0.25; uc.fac_vel_to_phys = 4.; subcluster_props Pc, Pp;
        subcluster_properties(up, tp, pl.view(), m300.data(), 300, zero, NULL, 1000, phi, Pp); subcluster_properties(uc, tp, cmv.view(), m300.data(), 300, zero, NULL, 1000, phi, Pc);
        check("T-P1f comoving input gives the same physical radii, energies, angular momentum and core", fabs(Pc.rhalf / Pp.rhalf - 1) <= 1e-10 && fabs(Pc.epot / Pp.epot - 1) <= 1e-10 && fabs(Pc.ekin / Pp.ekin - 1) <= 1e-10 && fabs(Pc.jspec / Pp.jspec - 1) <= 1e-9 && fabs(Pc.rcore / Pp.rcore - 1) <= 1e-10, Pc.rhalf / Pp.rhalf, 1);
    }
    { /* T-S8: hbt_sfr_core windowed birth-mass SFR (0 <= age < w, birth_msun > 0) */
        double acc[HBT_SFR_NWIN] = {0, 0, 0, 0, 0};
        hbt_sfr_add(-0.01, 100., acc);   /* negative age rejected */
        hbt_sfr_add(0.5, 0., acc);       /* zero birth mass rejected */
        hbt_sfr_add(0.5, -5., acc);      /* negative birth mass rejected */
        hbt_sfr_add(0.0, 2.0, acc);      /* age == 0 accepted in all 5 windows (1, 5, 10, 20, 40 Myr) */
        hbt_sfr_add(1.0, 3.0, acc);      /* age == 1 Myr excluded from 1 Myr window, included in >= 5 Myr */
        hbt_sfr_add(5.0, 7.0, acc);      /* age == 5 Myr excluded from 5 Myr window, included in >= 10 Myr */
        hbt_sfr_add(40.0, 11.0, acc);    /* age == 40 Myr excluded from all windows */
        check("T-S8a hbt_sfr_add boundary sums [2, 5, 12, 12, 12] Msun", acc[0] == 2.0 && acc[1] == 5.0 && acc[2] == 12.0 && acc[3] == 12.0 && acc[4] == 12.0, acc[2], 12.0);
        hbt_sfr_finish(acc);
        check("T-S8b hbt_sfr_finish rates [Msun / yr]", fabs(acc[0] - 2.0e-6) <= 1e-18 && fabs(acc[1] - 1.0e-6) <= 1e-18 && fabs(acc[2] - 1.2e-6) <= 1e-18 && fabs(acc[3] - 0.6e-6) <= 1e-18 && fabs(acc[4] - 0.3e-6) <= 1e-18, acc[0], 2.0e-6);
    }
    printf("failures=%d\n", nfail);
    return nfail ? 1 : 0;
}
