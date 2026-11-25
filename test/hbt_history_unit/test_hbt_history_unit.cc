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

static Links run_links(const hbt_history_params &par, const std::vector<ll> &ps, const std::vector<ll> &pr, const std::vector<ll> &cs, const std::vector<ll> &cr, ll nprev, ll ncurr)
{
    Links L; L.desc.resize(nprev); L.first_desc.resize(nprev); L.next_prog.resize(nprev); L.prog.resize(ncurr); L.first_prog.resize(ncurr); L.next_desc.resize(ncurr);
    std::vector<long> work(ps.size());
    hbt_descendant_links(par, ps.data(), pr.data(), cs.data(), cr.data(), (long)ps.size(), nprev, ncurr, L.desc.data(), L.first_desc.data(), L.next_prog.data(),
                         L.prog.data(), L.first_prog.data(), L.next_desc.data(), work.data());
    return L;
}

/* independent reference: dense score matrices, rows added in increasing rank per pair, chains by scanning */
static Links brute_links(int ntrack, double expo, const std::vector<ll> &ps, const std::vector<ll> &pr, const std::vector<ll> &cs, const std::vector<ll> &cr, ll nprev, ll ncurr)
{
    std::vector<double> D(nprev * ncurr, 0.), P(nprev * ncurr, 0.);
    for(ll rank = 0; rank < ntrack; rank++)
        for(size_t i = 0; i < ps.size(); i++)
        {
            if(pr[i] == rank) {D[ps[i] * ncurr + cs[i]] += 1. / (1. + pow((double)rank, expo));}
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
                for(int s = 0; s < ngen; s++) {c += (1ULL << g); g++; ck.push_back(hbt_key_make(pk[i].id, c)); anc.push_back(i); kind.push_back(1);}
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
            const long n = (long)ck.size(); std::vector<ll> osub(n), orank(n); long nexact = 0, nline = 0;
            hbt_history_match(pl, tk.data(), tsub.data(), trank.data(), NPREV, ck.data(), n, osub.data(), orank.data(), &nexact, &nline);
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
        /* prev 3: rank 0 to curr 6; two carriers of rank 1 (split child) to curr 5: equal scores 1.0, lower number wins */
        row(3, 0, 6, 40); row(3, 1, 5, 40); row(3, 1, 5, 41);
        /* prev 4, 5, 6 all into curr 7 (ranks 0); curr 7 ranks 0, 1, 2 from prev 6, 5, 4 */
        row(4, 0, 7, 2); row(5, 0, 7, 1); row(6, 0, 7, 0);
        const ll NP = 8, NC = 8;   /* prev 7 has no rows */
        Links L = run_links(par, ps, pr, cs, cr, NP, NC);
        check("T-D2a weight beats count: descendant of prev 0", L.desc[0] == 1, L.desc[0], 1);
        check("T-D2a descendant of prev 1 (15 lower-ranked beat rank 0)", L.desc[1] == 3, L.desc[1], 3);
        check("T-D2a only ranks >= 16 shared: no descendant", L.desc[2] == HBT_NONE, L.desc[2], -1);
        check("T-D2a ... but prev 2 is the progenitor of curr 4 (its particles lead curr 4)", L.prog[4] == 2 && L.first_desc[2] == 4, L.prog[4], 2);
        check("T-D2a equal scores: lower number (curr 5)", L.desc[3] == 5, L.desc[3], 5);
        check("T-D2a no rows: no descendant, no chain", L.desc[7] == HBT_NONE && L.first_desc[7] == HBT_NONE && L.next_prog[7] == HBT_NONE, L.desc[7], -1);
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
            Links L = run_links(par, ps, pr, cs, cr, NP, NC), B = brute_links(16, 0.5, ps, pr, cs, cr, NP, NC);
            tot += ndiff(L, B);
            for(ll p = 0; p < NP; p++) {if(L.desc[p] >= 0) {nlinks++;} else {nnone++;}}
        }
        check("T-D2b random catalogues: differences from brute force (6 arrays, 3 trials)", tot == 0, tot, 0);
        check("T-D2b the trials contain links and subhaloes without descendant", nlinks > 2000 && nnone >= 30, nnone, 30);
    }
    printf("failures=%d\n", nfail);
    return nfail ? 1 : 0;
}
