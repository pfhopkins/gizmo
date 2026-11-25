/* Unit test (T-G1) for structure/hbt/hbt_group_core.h: SUBFIND-HBT processing of one group made of a main halo and a
   satellite with known previous subhaloes. Units G = 1, main halo: Plummer sphere of mass 1 and scale radius 1.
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
#include "structure/hbt/hbt_group_core.h"

static int nfail = 0;
static void check(const char *name, bool ok, double val, double bar)
{
    printf("%s %s (%.6g, bar %.6g)\n", ok ? "PASS" : "FAIL", name, val, bar);
    if(!ok) {nfail++;}
}
static uint64_t rng_state = 5512611;
static double rnd() {rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17; return (double)(rng_state >> 11) / 9007199254740992.0;}
static void random_direction(double len, double *x)
{
    double z = 2 * rnd() - 1, phi = 2 * M_PI * rnd(), s = sqrt(1 - z * z);
    x[0] = len * s * cos(phi); x[1] = len * s * sin(phi); x[2] = len * z;
}
struct Set
{
    std::vector<double> pos, vel, mass, h, u; std::vector<int> type;
    long n() const {return (long)mass.size();}
    hbt_particles view() const {hbt_particles q; q.pos = pos.data(); q.vel = vel.data(); q.mass = mass.data(); q.h = h.data(); q.utherm = u.data(); return q;}
};
/* virial Plummer sphere: n particles, total mass mtot, scale a, centre c, bulk velocity vc */
static void add_plummer(Set &s, long n, double mtot, double a, const double *c, const double *vc, int type)
{
    const double vs = sqrt(mtot / a);
    for(long i = 0; i < n; i++)
    {
        double r; do {r = 1. / sqrt(pow(rnd() * 0.999 + 1e-10, -2. / 3.) - 1.);} while(r > 20);
        double q, g; do {q = rnd(); g = 0.1 * rnd();} while(g > q * q * pow(1 - q * q, 3.5));
        double x[3], v[3]; random_direction(a * r, x); random_direction(vs * q * sqrt(2.) * pow(1 + r * r, -0.25), v);
        for(int k = 0; k < 3; k++) {s.pos.push_back(x[k] + c[k]); s.vel.push_back(v[k] + vc[k]);}
        s.mass.push_back(mtot / n); s.h.push_back(0.01); s.u.push_back(0); s.type.push_back(type);
    }
}
static hbt_group_result process(const Set &s, const std::vector<long long> &prev, const std::vector<long long> &psize, const hbt_group_params &gp)
{
    hbt_unbind_params up = hbt_unbind_params_default();
    std::vector<long> idx(s.n()); for(long i = 0; i < s.n(); i++) {idx[i] = i;}
    hbt_group_result r;
    hbt_process_group(gp, up, hbt_tree_params_default(), s.view(), idx.data(), s.n(), prev.data(), psize.data(), hbt_gizmo_pair_potential(), s.n(), r);
    return r;
}
static long count_in(const hbt_group_result &r, long rank, long lo, long hi) {long k = 0; for(long j = r.first[rank]; j < r.first[rank] + r.len[rank]; j++) {if(r.order[j] >= lo && r.order[j] < hi) {k++;}} return k;}

int main()
{
    const long NM = 2000, NS = 300, N = NM + NS; const double zero[3] = {0, 0, 0};
    hbt_group_params def = hbt_group_params_default();
    check("defaults: minimum length 20, background by summed previous length", def.min_len == 20 && def.background_by_prevlen == 1, def.min_len, 20);
    Set s; add_plummer(s, NM, 1.0, 1.0, zero, zero, 1);
    {
        const double c[3] = {5, 0, 0}, vc[3] = {0, sqrt(pow(1 + 25., -1.5) * 125. / 5.), 0};   /* circular speed in the Plummer sphere at r = 5 */
        add_plummer(s, 100, 0.05, 0.1, c, vc, 0); add_plummer(s, 200, 0.10, 0.1, c, vc, 1);
        /* the two parts of the satellite were drawn for their own masses; rescale their internal speeds to the satellite's total mass 0.15 */
        for(long p = NM; p < N; p++) {const double f = sqrt(0.15 / (p < NM + 100 ? 0.05 : 0.10)); for(int k = 0; k < 3; k++) {s.vel[3 * p + k] = vc[k] + f * (s.vel[3 * p + k] - vc[k]);}}
    }
    /* previous catalogue: main = subhalo 4 (2000), satellite = subhalo 9 (300); 50 main particles never bound; 10 main particles from a subhalo 11 */
    std::vector<long long> prev(N), psize(N);
    for(long i = 0; i < N; i++) {prev[i] = (i < NM) ? 4 : 9; psize[i] = (i < NM) ? 2000 : 300;}
    for(long i = 0; i < 50; i++) {prev[i] = HBT_NONE; psize[i] = 0;}
    for(long i = 50; i < 60; i++) {prev[i] = 11; psize[i] = 10;}

    hbt_group_result a = process(s, prev, psize, def);
    printf("(a) %ld subhaloes; candidates %ld, short %ld, lost %ld, failed %ld\n", a.nsub(), a.ncand, a.ncand_short, a.ncand_lost, a.nfail);
    check("T-G1a two subhaloes", a.nsub() == 2 && a.nfail == 0, a.nsub(), 2);
    if(a.nsub() != 2) {printf("failures=%d\n", nfail); return 1;}
    const long main_a = count_in(a, 0, 0, NM), sat_a = count_in(a, 1, NM, N);
    check("T-G1a rank 0 is the pool subhalo with the background's previous number 4 and >= 97% of the main halo", a.from_pool[0] == 1 && a.prev_nr[0] == 4 && main_a >= 0.97 * NM, main_a / (double)NM, 0.97);
    check("T-G1a rank 1 has the satellite's previous number 9 and >= 90% of its particles", a.from_pool[1] == 0 && a.prev_nr[1] == 9 && sat_a >= 0.9 * NS, sat_a / (double)NS, 0.9);
    check("T-G1a no main particle in the satellite; the 10-particle candidate is counted as short", count_in(a, 1, 0, NM) == 0 && a.ncand_short == 1 && a.ncand == 1, a.ncand_short, 1);
    {
        std::vector<int> seen(N, 0); long twice = 0, wrong = 0;
        for(long j = 0; j < (long)a.order.size(); j++) {if(seen[a.order[j]]++) {twice++;}}
        for(long r = 0; r < a.nsub(); r++) {for(long j = a.first[r]; j < a.first[r] + a.len[r]; j++) {if(a.sub[a.order[j]] != r) {wrong++;}}}
        check("T-G1a every member once in the order list; subhalo labels agree with it", twice == 0 && wrong == 0 && (long)a.order.size() == N, twice + wrong, 0);
        long unsorted = 0;
        for(long r = 0; r < a.nsub(); r++) {for(long j = a.first[r] + 1; j < a.first[r] + a.len[r]; j++) {if(a.energy[a.order[j]] < a.energy[a.order[j - 1]]) {unsorted++;}}}
        long positive = 0; for(long i = 0; i < N; i++) {if(a.sub[i] >= 0 && a.energy[i] > 0) {positive++;}}
        check("T-G1e members in increasing binding energy, none positive", unsorted == 0 && positive == 0, unsorted + positive, 0);
    }
    { /* T-G1e: properties of the main subhalo */
        std::vector<long> idx(N); for(long i = 0; i < N; i++) {idx[i] = i;}
        hbt_unbind_params up = hbt_unbind_params_default(); hbt_subhalo_props p;
        hbt_subhalo_properties(up, s.view(), idx.data(), s.type.data(), a.order.data() + a.first[0], a.len[0], a.pot.data(), a.energy.data(), p);
        double msum = 0; long ebest = a.order[a.first[0]];
        for(long j = a.first[0]; j < a.first[0] + a.len[0]; j++) {msum += s.mass[a.order[j]];}
        check("T-G1e mass equals the sum over members; LenType sums to Len", fabs(p.mass / msum - 1) < 1e-14 && p.lentype[0] + p.lentype[1] == p.len && p.len == a.len[0] && fabs(p.masstype[1] / p.mass - 1) < 1e-12, p.mass, msum);
        check("T-G1e position (potential minimum) within 0.2 of the true centre", sqrt(p.pos[0] * p.pos[0] + p.pos[1] * p.pos[1] + p.pos[2] * p.pos[2]) <= 0.2, sqrt(p.pos[0] * p.pos[0] + p.pos[1] * p.pos[1] + p.pos[2] * p.pos[2]), 0.2);
        check("T-G1e half-mass radius vs the Plummer value 1.305, relative", fabs(p.halfmassrad / 1.305 - 1) <= 0.10, fabs(p.halfmassrad / 1.305 - 1), 0.10);
        check("T-G1e 1D velocity dispersion vs sqrt(pi/32) of the Plummer sphere, relative", fabs(p.veldisp / sqrt(M_PI / 32.) - 1) <= 0.10, fabs(p.veldisp / sqrt(M_PI / 32.) - 1), 0.10);
        check("T-G1e most bound member is the first in the order list", p.mostbound == ebest, p.mostbound, ebest);
        hbt_subhalo_props ps;
        hbt_subhalo_properties(up, s.view(), idx.data(), s.type.data(), a.order.data() + a.first[1], a.len[1], a.pot.data(), a.energy.data(), ps);
        check("T-G1e satellite: gas and dark matter counted by type, position within 0.05 of (5, 0, 0)", ps.lentype[0] > 80 && ps.lentype[1] > 160 && ps.lentype[0] + ps.lentype[1] == ps.len && fabs(ps.pos[0] - 5) <= 0.05 && fabs(ps.pos[1]) <= 0.05, ps.lentype[0], 80);
        check("T-G1e satellite: half-mass radius by type positive, total within 10% of 0.1305", ps.halfmassradtype[0] > 0 && ps.halfmassradtype[1] > 0 && fabs(ps.halfmassrad / 0.1305 - 1) <= 0.10, ps.halfmassrad, 0.1305);
    }
    { /* T-G1b: disrupted satellite */
        Set t = s;
        for(long p = NM; p < N; p++) {double v[3]; random_direction(10 * sqrt(2 * 1.15 / 5.), v); for(int k = 0; k < 3; k++) {t.vel[3 * p + k] = v[k];}}
        hbt_group_result b = process(t, prev, psize, def);
        check("T-G1b satellite at 10 escape speeds: one subhalo, none of its particles bound, candidate counted as lost", b.nsub() == 1 && count_in(b, 0, NM, N) == 0 && b.ncand_lost == 1 && count_in(b, 0, 0, NM) >= 0.97 * NM, b.nsub(), 1);
    }
    { /* T-G1c: no previous information */
        std::vector<long long> none(N, HBT_NONE), z(N, 0);
        hbt_group_result c = process(s, none, z, def);
        check("T-G1c seed: one subhalo from the pool with >= 97% of the particles bound in (a)", c.nsub() == 1 && c.from_pool[0] == 1 && c.prev_nr[0] == HBT_NONE && c.len[0] >= 0.97 * (a.len[0] + a.len[1]), c.nsub() ? c.len[0] : 0, 0.97 * (a.len[0] + a.len[1]));
    }
    { /* T-G1d: background rule */
        std::vector<long long> ps2 = psize; for(long i = NM; i < N; i++) {ps2[i] = 20000;}
        hbt_group_result d = process(s, prev, ps2, def);
        bool ok = (d.nsub() == 2) && d.prev_nr[0] == 4 && d.from_pool[0] == 0 && d.prev_nr[1] == 9 && d.from_pool[1] == 1;
        check("T-G1d satellite with the largest summed previous length is the background: main halo unbound as a candidate, satellite from the pool", ok, d.nsub(), 2);
        if(ok)
        {
            const long main_d = count_in(d, 0, 60, NM), sat_d = count_in(d, 1, NM, N);
            check("T-G1d satellite members within 2% of (a)", fabs((double)sat_d / sat_a - 1) <= 0.02 && count_in(d, 1, 0, NM) <= 0.02 * sat_a, (double)sat_d / sat_a, 1);
            check("T-G1d main halo: the members of (a) without the 60 pool particles, within 2%", fabs((double)main_d / count_in(a, 0, 60, NM) - 1) <= 0.02 && count_in(d, 0, 0, 60) == 0, (double)main_d / count_in(a, 0, 60, NM), 1);
        }
        hbt_group_params g0 = def; g0.background_by_prevlen = 0;
        hbt_group_result e = process(s, prev, ps2, g0);
        check("T-G1d rule 0 (most members here): identical to (a)", e.nsub() == 2 && e.order == a.order && e.from_pool[0] == 1, e.nsub(), 2);
    }
    { /* T-G1f (review): the group as a permuted subset of a larger particle array (list position != particle index, arrays longer than the group) */
        Set big; const long off = 137; const double far[3] = {500, 500, 500};
        add_plummer(big, off, 0.01, 1.0, far, zero, 1);   /* particles that are not in the group */
        std::vector<long> perm(N); for(long i = 0; i < N; i++) {perm[i] = i;}
        for(long i = N - 1; i > 0; i--) {std::swap(perm[i], perm[(long)(rnd() * (i + 1))]);}
        for(long i = 0; i < N; i++) {const long p = perm[i]; for(int k = 0; k < 3; k++) {big.pos.push_back(s.pos[3 * p + k]); big.vel.push_back(s.vel[3 * p + k]);} big.mass.push_back(s.mass[p]); big.h.push_back(s.h[p]); big.u.push_back(s.u[p]); big.type.push_back(s.type[p]);}
        add_plummer(big, 50, 0.01, 1.0, far, zero, 1);
        /* member list in the original order: member i is particle off + (position of i in perm) */
        std::vector<long> where(N), idx(N); for(long i = 0; i < N; i++) {where[perm[i]] = i;}
        for(long i = 0; i < N; i++) {idx[i] = off + where[i];}
        hbt_unbind_params up = hbt_unbind_params_default(); hbt_group_result f;
        hbt_process_group(def, up, hbt_tree_params_default(), big.view(), idx.data(), N, prev.data(), psize.data(), hbt_gizmo_pair_potential(), big.n(), f);
        check("T-G1f permuted subset of a larger array: same subhaloes and member order as (a)", f.nsub() == 2 && f.order == a.order && f.sub == a.sub, f.nsub(), 2);
    }
    { /* T-G1g (review): 100 main-halo particles carry the satellite's previous number: released by the satellite's unbinding, they bind in the pool */
        std::vector<long long> p2 = prev, z2 = psize; for(long i = 100; i < 200; i++) {p2[i] = 9; z2[i] = 300;}
        hbt_group_result g = process(s, p2, z2, def);
        check("T-G1g particles released by a candidate end in the pool subhalo", g.nsub() == 2 && count_in(g, 0, 100, 200) >= 97 && count_in(g, 1, 100, 200) <= 2 && count_in(g, 1, NM, N) >= 0.9 * NS, g.nsub() == 2 ? count_in(g, 0, 100, 200) : -1, 97);   /* a main-halo particle that happens to sit in the satellite may stay bound to it */
        if(g.nsub() == 2) {printf("T-G1g: of the 100 mislabelled particles %ld are in the pool subhalo, %ld in the satellite; satellite keeps %ld of its own\n", count_in(g, 0, 100, 200), count_in(g, 1, 100, 200), count_in(g, 1, NM, N));}
    }
    { /* T-G1h (review): the background rule uses the SUM of the previous sizes: a previous size of 10000 for the satellite (sum 3.0e6) stays below the main halo's 3.88e6 */
        std::vector<long long> ps3 = psize; for(long i = NM; i < N; i++) {ps3[i] = 10000;}
        hbt_group_result h = process(s, prev, ps3, def);
        check("T-G1h satellite sum 3.0e6 < main 3.88e6: main halo stays the background (a maximum or mean rule would pick the satellite)", h.nsub() == 2 && h.from_pool[0] == 1 && h.prev_nr[0] == 4 && h.order == a.order, h.nsub(), 2);
        /* equal sums: the candidate with more members here is the background */
        std::vector<long long> p4(N), z4(N); for(long i = 0; i < N; i++) {p4[i] = (i < NM) ? 9 : 4; z4[i] = (i < NM) ? 300 : 2000;}   /* numbers swapped: main = 9 with sum 6e5, satellite = 4 with sum 6e5 */
        hbt_group_result t = process(s, p4, z4, def);
        check("T-G1h equal sums: the candidate with more members here (the main halo, previous number 9) is the background, not the lower number", t.nsub() == 2 && t.from_pool[0] == 1 && t.prev_nr[0] == 9 && t.prev_nr[1] == 4, t.nsub() == 2 ? t.prev_nr[0] : -1, 9);
    }
    { /* half-mass radius convention: midpoint across the half-mass crossing; 0 if the innermost member holds half */
        Set c; const double xs[4] = {0.0, 1.0, 2.0, 4.0}; const double ms[4] = {1, 1, 1, 1};
        for(int i = 0; i < 4; i++) {c.pos.push_back(xs[i]); c.pos.push_back(0); c.pos.push_back(0); for(int k = 0; k < 3; k++) {c.vel.push_back(0);} c.mass.push_back(ms[i]); c.h.push_back(0.1); c.u.push_back(0); c.type.push_back(1);}
        const long idx[4] = {0, 1, 2, 3}, mem[4] = {0, 1, 2, 3}; const double pot[4] = {-5, -4, -3, -2}, en[4] = {-5, -4, -3, -2};
        hbt_unbind_params up = hbt_unbind_params_default(); hbt_subhalo_props p;
        hbt_subhalo_properties(up, c.view(), idx, c.type.data(), mem, 4, pot, en, p);
        check("half-mass radius of radii {0, 1, 2, 4} with equal masses: midpoint 0.5 between the first and the second", fabs(p.halfmassrad - 0.5) < 1e-14 && fabs(p.halfmassradtype[1] - 0.5) < 1e-14, p.halfmassrad, 0.5);
        c.mass[0] = 10;
        hbt_subhalo_properties(up, c.view(), idx, c.type.data(), mem, 4, pot, en, p);
        check("half-mass radius 0 if the innermost member holds half the mass", p.halfmassrad == 0, p.halfmassrad, 0);
    }
    printf("failures=%d\n", nfail);
    return nfail ? 1 : 0;
}
