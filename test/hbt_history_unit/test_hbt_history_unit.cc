/* Unit test (T-D1, T-D2) for structure/hbt/hbt_history_core.h: lookup of current particle keys in the previous
   catalogue's member table (with and without the lineage rule) and GADGET-4's descendant / progenitor links.
   Exit 0 only if every check passes. */
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <vector>
#include <algorithm>
#include "structure/hbt/hbt_history_core.h"

static int nfail = 0;
static void check(const char *name, bool ok, double val, double want)
{
    printf("%s %s (%.10g, expected %.10g)\n", ok ? "PASS" : "FAIL", name, val, want);
    if(!ok) {nfail++;}
}

static uint64_t rng_state = 1125202611;
static uint64_t rng_next() {rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17; return rng_state;}

typedef long long ll;
struct Links {std::vector<ll> desc, first_desc, next_prog, prog, first_prog, next_desc;};
static std::vector<ll> g_car;   /* carriers per row (used when its size equals the number of rows) */
static int g_status = 0;        /* return value of the last hbt_descendant_links call */

static Links run_links(const hbt_history_params &par, const std::vector<ll> &ps, const std::vector<ll> &pr, const std::vector<ll> &cs, const std::vector<ll> &cr, ll nprev, ll ncurr)
{
    Links L; L.desc.resize(nprev); L.first_desc.resize(nprev); L.next_prog.resize(nprev); L.prog.resize(ncurr); L.first_prog.resize(ncurr); L.next_desc.resize(ncurr);
    std::vector<long> work(ps.size());
    g_status = hbt_descendant_links(par, ps.data(), pr.data(), cs.data(), cr.data(), g_car.size() == ps.size() ? g_car.data() : (const ll *)0, (long)ps.size(), nprev, ncurr,
                                    L.desc.data(), L.first_desc.data(), L.next_prog.data(), L.prog.data(), L.first_prog.data(), L.next_desc.data(), work.data());
    return L;
}

static int g_share = 1;         /* the reference divides descendant weights by the carriers */

/* independent reference: dense score matrices, rows added in increasing rank per pair, chains by scanning */
static Links brute_links(int ntrack, double expo, const std::vector<ll> &ps, const std::vector<ll> &pr, const std::vector<ll> &cs, const std::vector<ll> &cr, ll nprev, ll ncurr)
{
    std::vector<double> D(nprev * ncurr, 0.), P(nprev * ncurr, 0.);
    for(ll rank = 0; rank < ntrack; rank++)
        for(size_t i = 0; i < ps.size(); i++)
        {
            if(pr[i] == rank) {D[ps[i] * ncurr + cs[i]] += 1. / (1. + pow((double)rank, expo)) / ((g_share && g_car.size() == ps.size()) ? (double)g_car[i] : 1.);}
            if(cr[i] == rank) {P[ps[i] * ncurr + cs[i]] += 1. / (1. + pow((double)rank, expo));}
        }
    Links L; L.desc.assign(nprev, -1); L.first_desc.assign(nprev, -1); L.next_prog.assign(nprev, -1); L.prog.assign(ncurr, -1); L.first_prog.assign(ncurr, -1); L.next_desc.assign(ncurr, -1);
    for(ll p = 0; p < nprev; p++) {double best = 0; for(ll c = 0; c < ncurr; c++) {if(D[p * ncurr + c] > best) {best = D[p * ncurr + c]; L.desc[p] = c;}}}
    for(ll c = 0; c < ncurr; c++) {double best = 0; for(ll p = 0; p < nprev; p++) {if(P[p * ncurr + c] > best) {best = P[p * ncurr + c]; L.prog[c] = p;}}}
    for(ll p = 0; p < nprev; p++)
    {
        if(L.desc[p] < 0) {continue;}
        if(L.first_prog[L.desc[p]] < 0) {L.first_prog[L.desc[p]] = p;}
        for(ll q = p + 1; q < nprev; q++) {if(L.desc[q] == L.desc[p]) {L.next_prog[p] = q; break;}}
    }
    for(ll c = 0; c < ncurr; c++)
    {
        if(L.prog[c] < 0) {continue;}
        if(L.first_desc[L.prog[c]] < 0) {L.first_desc[L.prog[c]] = c;}
        for(ll q = c + 1; q < ncurr; q++) {if(L.prog[q] == L.prog[c]) {L.next_desc[c] = q; break;}}
    }
    return L;
}

static long ndiff(const Links &a, const Links &b)
{
    long n = 0;
    const std::vector<ll> *x[6] = {&a.desc, &a.first_desc, &a.next_prog, &a.prog, &a.first_prog, &a.next_desc}, *y[6] = {&b.desc, &b.first_desc, &b.next_prog, &b.prog, &b.first_prog, &b.next_desc};
    for(int k = 0; k < 6; k++) {if(x[k]->size() != y[k]->size()) {n += 1000000;} else {for(size_t i = 0; i < x[k]->size(); i++) {if((*x[k])[i] != (*y[k])[i]) {n++;}}}}
    return n;
}

int main()
{
    hbt_history_params par = hbt_history_params_default();
    check("defaults are GADGET-4's: 16 tracked particles", par.ntrack == 16, par.ntrack, 16);
    check("defaults: weight exponent 0.5", par.exponent == 0.5, par.exponent, 0.5);
    check("defaults: lineage rule on", par.lineage == 1, par.lineage, 1);
    check("defaults: weight shared among carriers", par.share_weight == 1, par.share_weight, 1);
    check("weight of rank 0, 1, 4", hbt_track_weight(0, par) == 1. && hbt_track_weight(1, par) == 0.5 && fabs(hbt_track_weight(4, par) - 1. / 3.) < 1e-15, hbt_track_weight(4, par), 1. / 3.);
    check("weight of rank 15 is positive, of rank 16 zero", hbt_track_weight(15, par) > 0 && hbt_track_weight(16, par) == 0, hbt_track_weight(16, par), 0);

    { /* T-D1: lookup */
        const long NPREV = 20000;
        std::vector<hbt_key_t> pk(NPREV); std::vector<ll> psub(NPREV), prank(NPREV); std::vector<int> gen(NPREV);
        for(long i = 0; i < NPREV; i++)
        {
            gen[i] = (int)(rng_next() % 4);
            pk[i] = hbt_key_make(1000 + 7 * (uint64_t)i, gen[i] ? rng_next() % (1ULL << gen[i]) : 0);   /* one key per ID: no relatives inside the table */
            psub[i] = i / 50; prank[i] = i % 50;
        }
        /* current keys: survivors (90%), children of survivors and of vanished parents up to 3 generations, new IDs */
        std::vector<hbt_key_t> ck; std::vector<long> anc; std::vector<int> kind;   /* kind 0 survivor, 1 child, 2 new */
        long nvanished_with_child = 0;
        for(long i = 0; i < NPREV; i++)
        {
            const bool survives = (rng_next() % 10) != 0;
            if(survives) {ck.push_back(pk[i]); anc.push_back(i); kind.push_back(0);}
            if(rng_next() % 5 == 0)
            {
                uint64_t c = pk[i].child; int g = gen[i]; const int ngen = 1 + (int)(rng_next() % 3);
                for(int s = 0; s < ngen; s++) {c += (1ULL << g); g++; ck.push_back(hbt_key_make(pk[i].id, c)); anc.push_back(i); kind.push_back(s == 0 ? 1 : 3);}
                if(!survives) {nvanished_with_child++;}
            }
        }
        for(long i = 0; i < 3000; i++) {ck.push_back(hbt_key_make(900000000ULL + (uint64_t)i, rng_next() % 8)); anc.push_back(-1); kind.push_back(2);}
        /* shuffled input table */
        std::vector<long> perm(NPREV); for(long i = 0; i < NPREV; i++) {perm[i] = i;}
        for(long i = NPREV - 1; i > 0; i--) {std::swap(perm[i], perm[rng_next() % (uint64_t)(i + 1)]);}
        std::vector<hbt_key_t> tk(NPREV); std::vector<ll> tsub(NPREV), trank(NPREV); std::vector<long> work(NPREV);
        for(long i = 0; i < NPREV; i++) {tk[i] = pk[perm[i]]; tsub[i] = psub[perm[i]]; trank[i] = prank[perm[i]];}
        long ndup = hbt_history_build(tk.data(), tsub.data(), trank.data(), NPREV, work.data());
        check("T-D1 table built, duplicate keys", ndup == 0, ndup, 0);
        bool sorted = true; for(long i = 1; i < NPREV; i++) {if(hbt_key_cmp(tk[i - 1], tk[i]) >= 0) {sorted = false;}}
        check("T-D1 table sorted by key", sorted, sorted, 1);
        for(int lineage = 1; lineage >= 0; lineage--)
        {
            hbt_history_params pl = par; pl.lineage = lineage;
            const long n = (long)ck.size(); std::vector<ll> osub(n), orank(n); std::vector<long> oidx(n); long nexact = 0, nline = 0;
            hbt_history_match(pl, tk.data(), tsub.data(), trank.data(), NPREV, ck.data(), n, osub.data(), orank.data(), oidx.data(), &nexact, &nline);
            long badidx = 0; for(long i = 0; i < n; i++) {if((osub[i] == HBT_NONE) != (oidx[i] < 0) || (oidx[i] >= 0 && tsub[oidx[i]] != osub[i])) {badidx++;}}
            check("T-D1 table entries returned consistently", badidx == 0, badidx, 0);
            long want_exact = 0, want_line = 0, bad = 0, nchild = 0, nnew_resolved = 0;
            for(long i = 0; i < n; i++)
            {
                const bool expect = (kind[i] == 0) || (kind[i] == 1 && lineage);
                if(kind[i] == 0) {want_exact++;}
                if(kind[i] == 1) {nchild++; if(lineage) {want_line++;}}
                if(kind[i] == 2 && osub[i] != HBT_NONE) {nnew_resolved++;}
                if(expect) {if(osub[i] != psub[anc[i]] || orank[i] != prank[anc[i]]) {bad++;}}
                else if(osub[i] != HBT_NONE || orank[i] != HBT_NONE) {bad++;}
            }
            printf("lineage %d: %ld current keys, %ld survivors, %ld children (%ld vanished parents with children), 3000 new\n", lineage, n, want_exact, nchild, nvanished_with_child);
            check(lineage ? "T-D1 lineage on: wrong (subhalo, rank) assignments" : "T-D1 lineage off: wrong assignments (children must not resolve)", bad == 0, bad, 0);
            check("T-D1 exact matches counted", nexact == want_exact, nexact, want_exact);
            check("T-D1 lineage matches counted", nline == want_line, nline, want_line);
            check("T-D1 new keys resolved", nnew_resolved == 0, nnew_resolved, 0);
            check("T-D1 the case has children and vanished parents with children", nchild > 1000 && nvanished_with_child > 100, nchild, 1000);
        }
        tk[5] = tk[4];
        check("T-D1 control: a duplicated key is reported", hbt_history_build(tk.data(), tsub.data(), trank.data(), NPREV, work.data()) == 1, 1, 1);
    }

    { /* T-D1b: relatives in the table. Q = (5, 0) is a member; its child P = (5, 1) existed without an object; P's child is (5, 3) */
        hbt_key_t tk[3] = {hbt_key_make(5, 1), hbt_key_make(5, 0), hbt_key_make(9, 0)}; ll tsub[3] = {HBT_NONE, 3, 4}, trank[3] = {HBT_NONE, 2, 0}; long work[3];
        hbt_history_build(tk, tsub, trank, 3, work);
        hbt_key_t q[3] = {hbt_key_make(5, 3), hbt_key_make(5, 1), hbt_key_make(5, 0)}; ll osub[3], orank[3]; long oidx[3], ne, nl;
        hbt_history_match(par, tk, tsub, trank, 3, q, 3, osub, orank, oidx, &ne, &nl);
        check("T-D1b child of a parent that existed without an object: no object (not the grandparent's)", osub[0] == HBT_NONE && oidx[0] < 0, osub[0], -1);
        check("T-D1b the parent itself: no object; the grandparent: its own", osub[1] == HBT_NONE && osub[2] == 3 && orank[2] == 2, osub[2], 3);
        check("T-D1b counts: 1 exact, 0 by lineage", ne == 1 && nl == 0, ne, 1);
        /* control: even without P's entry, one-step lineage stops at the absent parent (does not jump to the grandparent) */
        hbt_key_t tk2[2] = {hbt_key_make(5, 0), hbt_key_make(9, 0)}; ll tsub2[2] = {3, 4}, trank2[2] = {2, 0};
        hbt_history_match(par, tk2, tsub2, trank2, 2, q, 1, osub, orank, oidx, &ne, &nl);
        check("T-D1b control: absent parent stops one-step lineage before grandparent", osub[0] == HBT_NONE && nl == 0, osub[0], -1);
    }

    { /* T-D2a: hand-built cases. Rows: prev subhalo, prev rank, curr subhalo, curr rank */
        std::vector<ll> ps, pr, cs, cr;
        auto row = [&](ll a, ll b, ll c, ll d) {ps.push_back(a); pr.push_back(b); cs.push_back(c); cr.push_back(d);};
        /* prev 0: ranks 0-5 go to curr 1 (weight 2.92), ranks 6-15 to curr 0 (10 particles, weight 2.40) */
        for(ll r = 0; r < 6; r++) {row(0, r, 1, 20 + r);}
        for(ll r = 6; r < 16; r++) {row(0, r, 0, 20 + r);}
        /* prev 1: rank 0 to curr 2, ranks 1-15 to curr 3 (weight 4.33) */
        row(1, 0, 2, 30); for(ll r = 1; r < 16; r++) {row(1, r, 3, 30 + r);}
        /* prev 2: only ranks >= 16 shared with curr 4; curr 4 holds them at ranks 0.. (so prev 2 is its progenitor) */
        for(ll r = 16; r < 30; r++) {row(2, r, 4, r - 16);}
        /* prev 3: two members of rank 0 (ranks within type), one to curr 6 and one to curr 5: equal scores, lower number wins */
        row(3, 0, 6, 40); row(3, 0, 5, 40);
        /* prev 4, 5, 6 all into curr 7 (ranks 0); curr 7 ranks 0, 1, 2 from prev 6, 5, 4 */
        row(4, 0, 7, 2); row(5, 0, 7, 1); row(6, 0, 7, 0);
        /* prev 7: untracked members lead curr 8 and curr 9: two descendants by progenitor, no descendant of its own */
        row(7, 20, 8, 0); row(7, 21, 9, 0);
        /* prev 8: the rank-2 member has two carriers in curr 10 (parent and split child), the rank-1 member is in curr 11 */
        row(8, 2, 10, 50); row(8, 2, 10, 51); row(8, 1, 11, 50);
        const ll NP = 10, NC = 12;   /* prev 9 has no rows */
        g_car.assign(ps.size(), 1); g_car[ps.size() - 3] = 2; g_car[ps.size() - 2] = 2;
        Links L = run_links(par, ps, pr, cs, cr, NP, NC);
        check("T-D2a links computed (status 0)", g_status == 0, g_status, 0);
        check("T-D2a two descendants of prev 7: first curr 8, next curr 9, end; prev 7 itself has no descendant",
              L.first_desc[7] == 8 && L.next_desc[8] == 9 && L.next_desc[9] == HBT_NONE && L.prog[8] == 7 && L.prog[9] == 7 && L.desc[7] == HBT_NONE, L.first_desc[7], 8);
        check("T-D2a shared weight (default): two carriers of rank 2 count 0.41, rank 1 counts 0.5: descendant of prev 8 is curr 11", L.desc[8] == 11, L.desc[8], 11);
        { hbt_history_params pn = par; pn.share_weight = 0; g_share = 0; Links N = run_links(pn, ps, pr, cs, cr, NP, NC);
          check("T-D2c full weight per carrier (share_weight 0): descendant of prev 8 flips to curr 10", N.desc[8] == 10, N.desc[8], 10);
          check("T-D2c share_weight 0 identical to the brute-force reference, differences", ndiff(N, brute_links(16, 0.5, ps, pr, cs, cr, NP, NC)) == 0, 0, 0); g_share = 1; }
        { std::vector<ll> bad = cs; bad[0] = NC; run_links(par, ps, pr, bad, cr, NP, NC); check("T-D2a object number out of range: status -1", g_status == -1, g_status, -1); }
        check("T-D2a weight beats count: descendant of prev 0", L.desc[0] == 1, L.desc[0], 1);
        check("T-D2a descendant of prev 1 (15 lower-ranked beat rank 0)", L.desc[1] == 3, L.desc[1], 3);
        check("T-D2a only ranks >= 16 shared: no descendant", L.desc[2] == HBT_NONE, L.desc[2], -1);
        check("T-D2a ... but prev 2 is the progenitor of curr 4 (its particles lead curr 4)", L.prog[4] == 2 && L.first_desc[2] == 4, L.prog[4], 2);
        check("T-D2a equal scores: lower number (curr 5)", L.desc[3] == 5, L.desc[3], 5);
        check("T-D2a no rows: no descendant, no chain", L.desc[9] == HBT_NONE && L.first_desc[9] == HBT_NONE && L.next_prog[9] == HBT_NONE, L.desc[9], -1);
        check("T-D2a chain of progenitors of curr 7: first 4, then 5, then 6, end", L.first_prog[7] == 4 && L.next_prog[4] == 5 && L.next_prog[5] == 6 && L.next_prog[6] == HBT_NONE, L.first_prog[7], 4);
        check("T-D2a main progenitor of curr 7 is prev 6 (holds curr rank 0)", L.prog[7] == 6, L.prog[7], 6);
        check("T-D2a curr ranks >= 16 only: no progenitor (curr 0, 1, 3)", L.prog[0] == HBT_NONE && L.prog[1] == HBT_NONE && L.prog[3] == HBT_NONE, L.prog[0], -1);
        Links B = brute_links(16, 0.5, ps, pr, cs, cr, NP, NC);
        check("T-D2a identical to the brute-force reference, differences", ndiff(L, B) == 0, ndiff(L, B), 0);
        /* T-D2c: the parameters act */
        hbt_history_params p1 = par; p1.ntrack = 1;
        check("T-D2c 1 tracked particle: descendant of prev 1 flips to curr 2", run_links(p1, ps, pr, cs, cr, NP, NC).desc[1] == 2, run_links(p1, ps, pr, cs, cr, NP, NC).desc[1], 2);
        hbt_history_params p0 = par; p0.exponent = 0;
        check("T-D2c equal weights (exponent 0): descendant of prev 0 flips to the majority, curr 0", run_links(p0, ps, pr, cs, cr, NP, NC).desc[0] == 0, run_links(p0, ps, pr, cs, cr, NP, NC).desc[0], 0);
    }

    { /* T-D2b: random catalogues against brute force */
        long tot = 0, nlinks = 0, nnone = 0;
        for(int trial = 0; trial < 3; trial++)
        {
            const ll NP = 1000, NC = 1000; const long n = 60000;
            std::vector<ll> ps(n), pr(n), cs(n), cr(n);
            for(long i = 0; i < n; i++)
            {
                ps[i] = (ll)(rng_next() % NP); pr[i] = (ll)(rng_next() % 60);
                cs[i] = (rng_next() % 3) ? (ps[i] * 7 + (ll)(rng_next() % 3)) % NC : (ll)(rng_next() % NC);   /* mostly a few targets per subhalo, some scatter */
                cr[i] = (ll)(rng_next() % 60);
            }
            for(ll p = 990; p < 1000; p++) {for(long i = 0; i < n; i++) {if(ps[i] == p) {pr[i] = 16 + pr[i] % 40;}}}   /* some subhaloes without tracked rows */
            g_car.resize(n); for(long i = 0; i < n; i++) {g_car[i] = 1 + (ll)(rng_next() % 3);}
            Links L = run_links(par, ps, pr, cs, cr, NP, NC), B = brute_links(16, 0.5, ps, pr, cs, cr, NP, NC);
            tot += ndiff(L, B);
            for(ll p = 0; p < NP; p++) {if(L.desc[p] >= 0) {nlinks++;} else {nnone++;}}
        }
        check("T-D2b random catalogues: differences from brute force (6 arrays, 3 trials)", tot == 0, tot, 0);
        check("T-D2b the trials contain links and subhaloes without descendant", nlinks > 2000 && nnone >= 30, nnone, 30);
    }
    { /* T-D4: ties decided by shared mass, fallback through all shared members (hbt_descendant_links_ext) */
        std::vector<ll> ps, pr, cs, cr; std::vector<double> ms;
        auto row = [&](ll a, ll b, ll c, ll d, double m) {ps.push_back(a); pr.push_back(b); cs.push_back(c); cr.push_back(d); ms.push_back(m);};
        /* prev 0: two members of rank 0 (ranks within type) go to curr 1 and curr 3, an untracked heavy member to curr 3 */
        row(0, 0, 1, 40, 1.); row(0, 0, 3, 41, 1.); row(0, 40, 3, 42, 10.);
        /* curr 5: its two rank-0 members come from prev 2 and prev 4, an untracked heavy one from prev 4 */
        row(2, 50, 5, 0, 1.); row(4, 51, 5, 0, 1.); row(4, 52, 5, 30, 7.);
        /* prev 6: equal scores and equal shared mass in curr 8 and curr 7: lower number */
        row(6, 0, 8, 60, 1.); row(6, 0, 7, 61, 1.);
        /* prev 9: only untracked members survive, all in curr 10 (where they are the leading members) */
        row(9, 20, 10, 0, 1.); row(9, 21, 10, 1, 1.); row(9, 22, 10, 2, 1.);
        /* prev 12: untracked survivors in two objects: rank 30 in curr 13, ranks 31 and 32 in curr 14 */
        row(12, 30, 13, 70, 1.); row(12, 31, 14, 71, 1.); row(12, 32, 14, 72, 1.);
        const ll NP = 13, NC = 15; const long n = (long)ps.size();   /* prev 11 has no rows */
        auto links = [&](const hbt_history_params &hp, const std::vector<long> &order, std::vector<ll> &desc, std::vector<ll> &prog, std::vector<char> &df, std::vector<char> &pf, bool with_mass, bool with_all)
        {
            std::vector<ll> a(n), b(n), c(n), d(n); std::vector<double> m(n);
            for(long i = 0; i < n; i++) {a[i] = ps[order[i]]; b[i] = pr[order[i]]; c[i] = cs[order[i]]; d[i] = cr[order[i]]; m[i] = ms[order[i]];}
            desc.assign(NP, -7); prog.assign(NC, -7); df.assign(NP, 9); pf.assign(NC, 9);
            std::vector<ll> fd(NP), np_(NP), fp(NC), nd(NC); std::vector<long> work(n);
            return hbt_descendant_links_ext(hp, a.data(), b.data(), c.data(), d.data(), (const ll *)0, with_mass ? m.data() : (const double *)0, with_all ? b.data() : (const ll *)0, with_all ? d.data() : (const ll *)0,
                                            n, NP, NC, desc.data(), fd.data(), np_.data(), prog.data(), fp.data(), nd.data(), df.data(), pf.data(), work.data());
        };
        std::vector<long> id(n); for(long i = 0; i < n; i++) {id[i] = i;}
        std::vector<ll> desc, prog, d2, p2; std::vector<char> df, pf, df2, pf2;
        check("default: fallback on", par.fallback == 1, par.fallback, 1);
        check("T-D4 links computed", links(par, id, desc, prog, df, pf, true, true) == 0, 0, 0);
        check("T-D4a equal scores: the object sharing more mass is the descendant (curr 3, not the lower number 1)", desc[0] == 3, desc[0], 3);
        check("T-D4a equal scores: the object sharing more mass is the progenitor (prev 4, not 2)", prog[5] == 4, prog[5], 4);
        check("T-D4a equal scores and equal mass: lower number (curr 7)", desc[6] == 7, desc[6], 7);
        links(par, id, d2, p2, df2, pf2, false, true);
        check("T-D4a control: without masses the lower number wins (curr 1, prev 2)", d2[0] == 1 && p2[5] == 2, d2[0], 1);
        check("T-D4c no tracked survivor: linked through all shared members and flagged (prev 9 -> curr 10)", desc[9] == 10 && df[9] == 1, desc[9], 10);
        check("T-D4c ... curr 10 has prev 9 as progenitor by its own tracked members, not flagged", prog[10] == 9 && pf[10] == 0, prog[10], 9);
        check("T-D4c fallback weighs the ranks: prev 12 -> curr 14 (ranks 31 + 32 beat rank 30)", desc[12] == 14 && df[12] == 1, desc[12], 14);
        check("T-D4c no shared member: no link, no flag (prev 11)", desc[11] == HBT_NONE && df[11] == 0, desc[11], -1);
        check("T-D4c links by tracked members are not flagged (prev 0, prev 6)", df[0] == 0 && df[6] == 0 && pf[5] == 0, df[0], 0);
        check("T-D4c progenitor side: curr 1 (its members have current ranks >= 16) gets prev 0 by fallback, flagged; curr 13 gets prev 12", prog[1] == 0 && pf[1] == 1 && prog[13] == 12 && pf[13] == 1 && prog[14] == 12 && pf[14] == 1, prog[1], 0);
        {   /* fallback with ranks that differ from the tracked ranks (gas: no tracked rank), a choice against the member count, and shared carriers */
            const ll a[6] = {0, 0, 0, 1, 1, 1}, tr[6] = {-1, -1, -1, -1, -1, -1}, ra[6] = {16, 200, 300, 5, 5, 6}, c[6] = {0, 1, 1, 2, 3, 3}, ctr[6] = {-1, -1, -1, -1, -1, -1}, cra[6] = {40, 41, 42, 43, 44, 45}, car[6] = {1, 1, 1, 2, 2, 1};
            const double m6[6] = {1, 1, 1, 1, 1, 1}; ll de[2], fd[2], nx[2], pg[4], fp[4], nd[4]; char f1[2], f2[4]; long wk[6];
            hbt_descendant_links_ext(par, a, tr, c, ctr, car, m6, ra, cra, 6, 2, 4, de, fd, nx, pg, fp, nd, f1, f2, wk);
            check("T-D4c members without tracked rank: prev 0 -> curr 0 (rank 16 alone, 0.2, beats ranks 200 + 300, 0.12, held by two members)", de[0] == 0 && f1[0] == 1, de[0], 0);
            check("T-D4c carriers in the fallback: the rank-5 member with two carriers (curr 2 and 3) counts half in each: prev 1 -> curr 3 (0.155 + 0.29 vs 0.155)", de[1] == 3 && f1[1] == 1, de[1], 3);
            check("T-D4c progenitor fallback through the all-member ranks: curr 0, 1 <- prev 0; curr 2, 3 <- prev 1, all flagged", pg[0] == 0 && pg[1] == 0 && pg[2] == 1 && pg[3] == 1 && f2[0] == 1 && f2[3] == 1, pg[3], 1);
            hbt_history_params nos = par; nos.share_weight = 0;
            hbt_descendant_links_ext(nos, a, tr, c, ctr, car, m6, ra, cra, 6, 2, 4, de, fd, nx, pg, fp, nd, f1, f2, wk);
            check("T-D4c control: full weight per carrier: prev 1 -> curr 3 still (0.31 + 0.29 vs 0.31)", de[1] == 3, de[1], 3);
            /* three members of rank 5: one whole in curr 2 (0.309), two with two carriers each in curr 3 (0.1545 + 0.1545 = 0.309 exactly) */
            const ll ra2[6] = {16, 200, 300, 5, 5, 5}, car2[6] = {1, 1, 1, 1, 2, 2};
            hbt_descendant_links_ext(par, a, tr, c, ctr, car2, m6, ra2, cra, 6, 2, 4, de, fd, nx, pg, fp, nd, f1, f2, wk);
            check("T-D4c equal fallback scores (0.309 each) are decided by the shared mass: prev 1 -> curr 3 (two members)", de[1] == 3, de[1], 3);
            const double m7[6] = {1, 1, 1, 5, 1, 1};
            hbt_descendant_links_ext(par, a, tr, c, ctr, car2, m7, ra2, cra, 6, 2, 4, de, fd, nx, pg, fp, nd, f1, f2, wk);
            check("T-D4c ... and with the heavier member in curr 2 the descendant is curr 2", de[1] == 2, de[1], 2);
        }
        hbt_history_params nofb = par; nofb.fallback = 0;
        links(nofb, id, d2, p2, df2, pf2, true, true);
        long other = 0;
        for(ll q = 0; q < NP; q++) {if(!df[q] && d2[q] != desc[q]) {other++;} if(df[q] && d2[q] != HBT_NONE) {other++;}}
        for(ll q = 0; q < NC; q++) {if(!pf[q] && p2[q] != prog[q]) {other++;} if(pf[q] && p2[q] != HBT_NONE) {other++;}}
        check("T-D4c control: fallback off: prev 9 and prev 12 have no descendant; links by tracked members unchanged, fallback links gone", d2[9] == HBT_NONE && d2[12] == HBT_NONE && df2[9] == 0 && other == 0, other, 0);
        links(par, id, d2, p2, df2, pf2, true, false);
        check("T-D4c without the all-member ranks no fallback is possible", d2[9] == HBT_NONE && d2[12] == HBT_NONE, d2[9], -1);
        /* T-D4b: permuted rows */
        bool same = true;
        for(int trial = 0; trial < 20; trial++)
        {
            std::vector<long> perm = id; for(long i = n - 1; i > 0; i--) {std::swap(perm[i], perm[rng_next() % (uint64_t)(i + 1)]);}
            links(par, perm, d2, p2, df2, pf2, true, true);
            if(d2 != desc || p2 != prog || df2 != df || pf2 != pf) {same = false;}
        }
        check("T-D4b permuted rows (20 orders): identical links and flags", same, same, 1);
        /* T-D4d: on random catalogues the extended call leaves every link of the plain call unchanged and only adds fallback links */
        long changed = 0, added = 0, flagged_wrong = 0;
        for(int trial = 0; trial < 3; trial++)
        {
            const ll RP = 1000, RC = 1000; const long m = 60000;
            std::vector<ll> a(m), b(m), c(m), d(m);
            for(long i = 0; i < m; i++) {a[i] = (ll)(rng_next() % RP); b[i] = (ll)(rng_next() % 60); c[i] = (rng_next() % 3) ? (a[i] * 7 + (ll)(rng_next() % 3)) % RC : (ll)(rng_next() % RC); d[i] = (ll)(rng_next() % 60);}
            for(ll q = 990; q < 1000; q++) {for(long i = 0; i < m; i++) {if(a[i] == q) {b[i] = 16 + b[i] % 40;}}}
            g_car.clear();
            Links plain = run_links(par, a, b, c, d, RP, RC);
            std::vector<ll> de(RP), fd(RP), np_(RP), pg(RC), fp(RC), nd(RC); std::vector<char> f1(RP), f2(RC); std::vector<long> work(m);
            hbt_descendant_links_ext(par, a.data(), b.data(), c.data(), d.data(), (const ll *)0, (const double *)0, b.data(), d.data(), m, RP, RC, de.data(), fd.data(), np_.data(), pg.data(), fp.data(), nd.data(), f1.data(), f2.data(), work.data());
            for(ll q = 0; q < RP; q++) {if(plain.desc[q] != HBT_NONE) {if(de[q] != plain.desc[q]) {changed++;} if(f1[q]) {flagged_wrong++;}} else if(de[q] != HBT_NONE) {added++; if(!f1[q]) {flagged_wrong++;}}}
            for(ll q = 0; q < RC; q++) {if(plain.prog[q] != HBT_NONE && pg[q] != plain.prog[q]) {changed++;}}
        }
        check("T-D4d random catalogues: links of the plain call changed by the extended call", changed == 0, changed, 0);
        check("T-D4d ... fallback links added for the objects without tracked rows, all flagged", added >= 20 && flagged_wrong == 0, added, 20);
    }
    printf("failures=%d\n", nfail);
    return nfail ? 1 : 0;
}
