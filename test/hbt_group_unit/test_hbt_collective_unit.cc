/* Unit test (STL-548) for the collective unbinding: hbt_unbind_dist.h on R ranks (threads with an in-process exchange in place
   of MPI) against hbt_unbind on one rank, and hbt_process_group with a runner (candidates on compact copies, large sets by
   hbt_unbind_dist) against hbt_process_group alone. Every comparison is bitwise. Exit 0 only if every check passes. */
#define NUMDIMS 3
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <vector>
#include <algorithm>
#include <thread>
#include <mutex>
#include <condition_variable>
#include "mesh/kernel.h"
#include "structure/hbt/hbt_unbind_core.h"
#include "structure/hbt/hbt_kernel_gizmo.h"
#include "structure/hbt/hbt_group_core.h"
#include "structure/hbt/hbt_unbind_dist.h"

static int nfail = 0;
static void check(const char *name, bool ok, double val, double bar)
{
    printf("%s %s (%.6g, bar %.6g)\n", ok ? "PASS" : "FAIL", name, val, bar);
    if(!ok) {nfail++;}
}
static uint64_t rng_state = 8812611;
static double rnd() {rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17; return (double)(rng_state >> 11) / 9007199254740992.0;}
static void random_direction(double len, double *x)
{
    double z = 2 * rnd() - 1, phi = 2 * M_PI * rnd(), s = sqrt(1 - z * z);
    x[0] = len * s * cos(phi); x[1] = len * s * sin(phi); x[2] = len * z;
}
struct Set
{
    std::vector<double> pos, vel, mass, h, u;
    long n() const {return (long)mass.size();}
    hbt_particles view() const {hbt_particles q; q.pos = pos.data(); q.vel = vel.data(); q.mass = mass.data(); q.h = h.data(); q.utherm = u.data(); return q;}
    void add(const double *x, const double *v, double m, double hh, double uu) {for(int k = 0; k < 3; k++) {pos.push_back(x[k]); vel.push_back(v[k]);} mass.push_back(m); h.push_back(hh); u.push_back(uu);}
};
/* virial Plummer sphere (G = 1) of n particles, mass mtot, scale a, centre c, bulk velocity vc; a fraction ffast at 2 escape speeds; gas-like u for every 7th */
static void add_plummer(Set &s, long n, double mtot, double a, const double *c, const double *vc, double ffast)
{
    const double vs = sqrt(mtot / a);
    for(long i = 0; i < n; i++)
    {
        double r; do {r = 1. / sqrt(pow(rnd() * 0.999 + 1e-10, -2. / 3.) - 1.);} while(r > 20);
        double q, g; do {q = rnd(); g = 0.1 * rnd();} while(g > q * q * pow(1 - q * q, 3.5));
        if(rnd() < ffast) {q = 2.0;}
        double x[3], v[3]; random_direction(a * r, x); random_direction(vs * q * sqrt(2.) * pow(1 + r * r, -0.25), v);
        for(int k = 0; k < 3; k++) {x[k] += c[k]; v[k] += vc[k];}
        s.add(x, v, mtot / n, 0.01 * a, (i % 7 == 0) ? 0.05 * vs * vs : 0.);
    }
}

/* in-process exchange among R threads */
struct World
{
    int R; std::mutex mu; std::condition_variable cv; int count = 0; long gen = 0;
    std::vector<std::vector<double> > bd; std::vector<std::vector<long long> > bl;
    explicit World(int r) : R(r), bd(r), bl(r) {}
    void barrier() {std::unique_lock<std::mutex> lk(mu); const long g = gen; if(++count == R) {count = 0; gen++; cv.notify_all();} else {cv.wait(lk, [&] {return gen != g;});}}
    hbt_dist_comm comm(int r)
    {
        hbt_dist_comm c; c.rank = r; c.size = R;
        c.sum = [this, r](std::vector<long long> &v) {bl[r] = v; barrier(); std::vector<long long> t(v.size(), 0); for(int s = 0; s < R; s++) {for(size_t i = 0; i < v.size(); i++) {t[i] += bl[s][i];}} barrier(); v = t;};
        c.gather_d = [this, r](const std::vector<double> &m, std::vector<double> &a) {bd[r] = m; barrier(); a.clear(); for(int s = 0; s < R; s++) {a.insert(a.end(), bd[s].begin(), bd[s].end());} barrier();};
        c.gather_ll = [this, r](const std::vector<long long> &m, std::vector<long long> &a) {bl[r] = m; barrier(); a.clear(); for(int s = 0; s < R; s++) {a.insert(a.end(), bl[s].begin(), bl[s].end());} barrier();};
        return c;
    }
};

/* the set q (members 0 .. n-1) unbound by R threads; outcome as one rank sees it: bound list, potentials and energies of all bound members */
struct DistOut {long nb; int status, iter; std::vector<long> d; std::vector<double> pot, en;};
static DistOut run_dist(const hbt_unbind_params &par, const hbt_tree_params &tp, const hbt_particles &q, long n, int R)
{
    World w(R); std::vector<DistOut> res(R); std::vector<std::thread> th;
    for(int r = 0; r < R; r++)
    {
        th.emplace_back([&, r]()
        {
            long o0, o1; hbt_dist_own_range(n, r, R, &o0, &o1);
            std::vector<double> vel(q.vel + 3 * o0, q.vel + 3 * o1), uth(q.utherm + o0, q.utherm + o1), pot(o1 - o0 + 1), en(o1 - o0 + 1);
            hbt_particles rq = q; rq.vel = nullptr; rq.utherm = nullptr;
            hbt_tree_potential<hbt_gizmo_pair_potential> prov; prov.q = rq; prov.box = par.box; prov.phi = hbt_gizmo_pair_potential(); prov.par = tp;
            hbt_unbind_info info; DistOut &o = res[r];
            hbt_unbind_params pr = par; pr.progress_seconds = 0;
            o.nb = hbt_unbind_dist(pr, rq, n, o0, o1, vel.data(), uth.data(), prov, w.comm(r), o.d, pot.data(), en.data(), &info);
            o.status = info.status; o.iter = info.iterations; o.pot.assign(n, NAN); o.en.assign(n, NAN);
            for(long k = 0; k < o.nb; k++) {if(o.d[k] >= o0 && o.d[k] < o1) {o.pot[o.d[k]] = pot[o.d[k] - o0]; o.en[o.d[k]] = en[o.d[k] - o0];}}
        });
    }
    for(auto &t : th) {t.join();}
    DistOut all = res[0]; bool same = true;
    for(int r = 1; r < R; r++) {same = same && res[r].nb == all.nb && res[r].d == all.d && res[r].status == all.status && res[r].iter == all.iter;}
    if(!same) {all.status = -99;}
    for(int r = 1; r < R; r++) {for(long k = 0; k < all.nb; k++) {const long p = all.d[k]; if(isnan(all.pot[p])) {all.pot[p] = res[r].pot[p]; all.en[p] = res[r].en[p];}}}
    return all;
}
static bool bits_equal(double a, double b) {return memcmp(&a, &b, sizeof(double)) == 0;}

int main()
{
    const hbt_tree_params tp = hbt_tree_params_default();
    { /* hbt_unbind_dist against hbt_unbind: open box, and periodic comoving with Hubble flow */
        for(int variant = 0; variant < 2; variant++)
        {
            Set s; const double c0[3] = {0, 0, 0}, c1[3] = {3, 0.5, -1}, v0[3] = {0, 0, 0}, v1[3] = {0.3, -0.2, 0.1};
            add_plummer(s, 24000, 1.0, 1.0, c0, v0, 0.05); add_plummer(s, 6000, 0.25, 0.4, c1, v1, 0.02);
            hbt_unbind_params par = hbt_unbind_params_default();
            if(variant == 1)
            {
                par.box = 200; par.fac_vel_to_phys = 1. / 0.5; par.fac_hubbleflow = 0.1; par.fac_comov_to_phys = 0.5;
                for(long i = 0; i < s.n(); i++) {for(int k = 0; k < 3; k++) {double &x = s.pos[3 * i + k]; x += 199.0; if(x >= 200) {x -= 200;} if(x < 0) {x += 200;}}}
            }
            const long n = s.n(); const hbt_particles q = s.view();
            std::vector<long> d(n), removed(n); std::vector<double> pot(n), en(n), work(n);
            for(long i = 0; i < n; i++) {d[i] = i;}
            hbt_tree_potential<hbt_gizmo_pair_potential> prov; prov.q = q; prov.box = par.box; prov.phi = hbt_gizmo_pair_potential(); prov.par = tp;
            hbt_unbind_info info; const long nb = hbt_unbind(par, q, prov, d.data(), n, pot.data(), en.data(), removed.data(), work.data(), &info);
            printf("variant %d: one rank: %ld of %ld bound, %d potential evaluations, status %d\n", variant, nb, n, info.iterations, info.status);
            check("reference unbinding removes members over several potential evaluations", info.status == 0 && nb < n - 500 && nb > n / 2 && info.iterations >= 3, (double)nb, (double)n);
            for(int R : {1, 2, 3, 5, 8})
            {
                const DistOut o = run_dist(par, tp, q, n, R);
                long nbad = 0;
                if(o.nb == nb) {for(long k = 0; k < nb; k++) {const long p = d[k]; if(o.d[k] != p || !bits_equal(o.pot[p], pot[p]) || !bits_equal(o.en[p], en[p])) {nbad++;}}}
                char name[200]; snprintf(name, 200, "variant %d, %d ranks: bound list, potentials and energies bitwise the one-rank result", variant, R);
                check(name, o.status == 0 && o.nb == nb && o.iter == info.iterations && nbad == 0, (double)nbad, 0);
            }
        }
    }
    { /* small set (direct sum, one block): every rank but the first owns nothing */
        Set s; const double c0[3] = {0, 0, 0}, v0[3] = {0, 0, 0}; add_plummer(s, 1500, 1.0, 1.0, c0, v0, 0.1);
        const long n = s.n(); const hbt_particles q = s.view(); hbt_unbind_params par = hbt_unbind_params_default();
        std::vector<long> d(n), removed(n); std::vector<double> pot(n), en(n), work(n); for(long i = 0; i < n; i++) {d[i] = i;}
        hbt_tree_potential<hbt_gizmo_pair_potential> prov; prov.q = q; prov.box = 0; prov.phi = hbt_gizmo_pair_potential(); prov.par = tp;
        hbt_unbind_info info; const long nb = hbt_unbind(par, q, prov, d.data(), n, pot.data(), en.data(), removed.data(), work.data(), &info);
        const DistOut o = run_dist(par, tp, q, n, 4); long nbad = 0;
        if(o.nb == nb) {for(long k = 0; k < nb; k++) {const long p = d[k]; if(o.d[k] != p || !bits_equal(o.pot[p], pot[p]) || !bits_equal(o.en[p], en[p])) {nbad++;}}}
        check("1500 members on 4 ranks (direct sum): bitwise the one-rank result", o.status == 0 && o.nb == nb && nbad == 0, (double)nbad, 0);
    }
    { /* radix selection: the value nth_element finds, with duplicates, signed zeros and negatives */
        std::vector<double> v; for(int i = 0; i < 3000; i++) {v.push_back((i % 11 == 0) ? 0.0 : (i % 13 == 0) ? -0.0 : (rnd() - 0.6) * pow(10., (int)(rnd() * 20) - 10));}
        for(int i = 0; i < 50; i++) {v.push_back(v[i * 7]);}
        long nbad = 0;
        for(int R : {1, 3, 7})
        {
            for(long k : {0L, 1L, 17L, 1500L, (long)v.size() - 2, (long)v.size() - 1})
            {
                std::vector<double> w(v); std::nth_element(w.begin(), w.begin() + k, w.end()); const double ref = w[k];
                World wd(R); std::vector<double> got(R); std::vector<std::thread> th;
                for(int r = 0; r < R; r++) {th.emplace_back([&, r]() {std::vector<uint64_t> key; for(size_t i = r; i < v.size(); i += R) {key.push_back(hbt_dist_key(v[i]));} got[r] = hbt_dist_select(key, k, wd.comm(r));});}
                for(auto &t : th) {t.join();}
                for(int r = 0; r < R; r++) {if(!(got[r] == ref)) {nbad++;}}
            }
        }
        check("radix selection of rank k equals nth_element (3 rank counts, 6 ranks k)", nbad == 0, (double)nbad, 0);
        long nk = 0; for(double x : v) {if(!bits_equal(hbt_dist_unkey(hbt_dist_key(x)), x)) {nk++;}}
        check("order-preserving key is invertible", nk == 0, (double)nk, 0);
    }
    { /* hbt_process_group with a runner: candidates on compact copies (large ones by R threads), the pool by R threads */
        Set s; const double c0[3] = {0, 0, 0}, c1[3] = {2.5, 0, 0}, c2[3] = {-2, 1, 0}, v0[3] = {0, 0, 0}, v1[3] = {0, 0.3, 0}, v2[3] = {0.1, 0, 0.2};
        add_plummer(s, 20000, 1.0, 1.0, c0, v0, 0.03); add_plummer(s, 9000, 0.3, 0.3, c1, v1, 0.03); add_plummer(s, 600, 0.01, 0.05, c2, v2, 0.0); add_plummer(s, 300, 0.005, 0.05, c2, v2, 0.5);
        const long n0 = s.n(); std::vector<long long> prev0(n0), size0(n0);
        for(long i = 0; i < n0; i++) {prev0[i] = (i < 20000) ? 4 : (i < 29000) ? 7 : (i < 29600) ? 11 : HBT_NONE; size0[i] = (i < 20000) ? 22000 : (i < 29000) ? 10000 : (i < 29600) ? 700 : 0;}
        for(long i = 0; i < 20000; i += 997) {prev0[i] = 7; size0[i] = 10000;}   /* main-halo members that were in the satellite */
        for(long i = 20000; i < 20010; i++) {prev0[i] = 15; size0[i] = 10;}   /* a short candidate */
        /* storage order shuffled: candidates are not contiguous in list position */
        std::vector<long> perm(n0); for(long i = 0; i < n0; i++) {perm[i] = i;}
        for(long i = n0 - 1; i > 0; i--) {std::swap(perm[i], perm[(long)(rnd() * (i + 1))]);}
        Set g; std::vector<long long> prev(n0), psize(n0);
        for(long i = 0; i < n0; i++) {const long p = perm[i]; g.add(&s.pos[3 * p], &s.vel[3 * p], s.mass[p], s.h[p], s.u[p]); prev[i] = prev0[p]; psize[i] = size0[p];}
        const long n = g.n(); const hbt_particles q = g.view(); std::vector<long> idx(n); for(long i = 0; i < n; i++) {idx[i] = i;}
        hbt_group_params gp = hbt_group_params_default(); hbt_unbind_params up = hbt_unbind_params_default();
        hbt_group_result a; hbt_process_group(gp, up, tp, q, idx.data(), n, prev.data(), psize.data(), hbt_gizmo_pair_potential(), n, a);
        printf("group: %ld subhaloes, lengths", a.nsub()); for(long k = 0; k < a.nsub(); k++) {printf(" %ld", a.len[k]);} printf("; candidates %ld, short %ld, lost %ld\n", a.ncand, a.ncand_short, a.ncand_lost);
        check("reference group: at least the pool and the satellite, one short candidate", a.nsub() >= 2 && a.ncand_short == 1, (double)a.nsub(), 2);
        hbt_unbind_params par = up; par.min_len = gp.min_len;
        for(long coll_min : {1000L, 100000L})
        {
            for(int R : {2, 5})
            {
                auto coll_set = [&](const std::vector<long> &set, hbt_set_outcome &o)
                {
                    o = hbt_set_outcome(); const long m = (long)set.size(); if(m < par.min_len) {return;}
                    Set c; for(long p : set) {c.add(&g.pos[3 * p], &g.vel[3 * p], g.mass[p], g.h[p], g.u[p]);}
                    const DistOut r = run_dist(par, tp, c.view(), m, R);
                    if(r.status != 0) {o.st = 2; return;}
                    if(r.nb < par.min_len) {return;}
                    o.st = 1; for(long k = 0; k < r.nb; k++) {o.mem.push_back(set[r.d[k]]); o.pot.push_back(r.pot[r.d[k]]); o.en.push_back(r.en[r.d[k]]);}
                };
                hbt_group_runner run; long ncalls = 0;
                run.cands = [&](const std::vector<std::vector<long> > &sets, std::vector<hbt_set_outcome> &out)
                {
                    ncalls++;
                    for(size_t t = 0; t < sets.size(); t++)
                    {
                        if((long)sets[t].size() > coll_min) {coll_set(sets[t], out[t]); continue;}
                        Set c; for(long p : sets[t]) {c.add(&g.pos[3 * p], &g.vel[3 * p], g.mass[p], g.h[p], g.u[p]);}
                        hbt_set_outcome o; hbt_unbind_compact(par, tp, c.view(), (long)sets[t].size(), hbt_gizmo_pair_potential(), o);
                        for(long &k : o.mem) {k = sets[t][k];}
                        out[t] = o;
                    }
                };
                run.pool = [&](const std::vector<long> &set, hbt_set_outcome &o) {ncalls++; coll_set(set, o);};
                hbt_group_result b; hbt_process_group(gp, up, tp, q, idx.data(), n, prev.data(), psize.data(), hbt_gizmo_pair_potential(), n, b, &run);
                long nbad = 0;
                for(long i = 0; i < n; i++) {if(a.sub[i] != b.sub[i] || (a.sub[i] >= 0 && (!bits_equal(a.pot[i], b.pot[i]) || !bits_equal(a.energy[i], b.energy[i])))) {nbad++;}}
                const bool same = a.order == b.order && a.len == b.len && a.first == b.first && a.prev_nr == b.prev_nr && a.from_pool == b.from_pool && a.ncand == b.ncand && a.ncand_short == b.ncand_short && a.ncand_lost == b.ncand_lost && a.nfail == b.nfail;
                char name[200]; snprintf(name, 200, "group with runner (sets above %ld members on %d ranks): bitwise the one-rank result, runner called twice", coll_min, R);
                check(name, same && nbad == 0 && ncalls == 2, (double)nbad, 0);
            }
        }
    }
    printf("failures=%d\n", nfail);
    return nfail ? 1 : 0;
}
