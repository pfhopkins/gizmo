#ifndef HBT_HISTORY_CORE_H
#define HBT_HISTORY_CORE_H
/* History between two catalogues, for SUBFIND-HBT and SUBCLUSTER and their merger trees.
   (1) Table of the previous catalogue's members: key -> (object number, rank in the object), sorted by key. A current
       particle is looked up by its key or, with the lineage rule, by its nearest ancestor (a split child or a spawned
       star counts for its parent's object and rank; structure/hbt/hbt_key.h).
   (2) Descendant and progenitor links after GADGET-4 mergertree/descendant.cc, from rows (previous object, previous
       rank, current object, current rank), one per current particle that is in an object at both times:
       descendant of a previous object = current object with the largest sum of weights 1/(1 + rank_prev^exponent)
       over rows with rank_prev < ntrack; progenitor of a current object = the same with the current ranks. A zero
       score gives no link, equal scores the lower number. NextProg chains the previous objects with the same
       descendant in increasing number and FirstProg is the lowest of them; NextDesc / FirstDesc the same for current
       objects with the same progenitor.
       Differences from GADGET-4: scores are summed in double and the rows of a pair in rank order, so equal sets of
       ranks give equal scores (GADGET-4: float, in the order its sort leaves; near-ties can resolve differently);
       ranks are not clipped at 255 (matters only for ntrack > 255); with share_weight a previous member carried by
       several current particles (lineage: parent and children) spreads its weight evenly over them, so its weight is
       counted once (GADGET-4 has no splits; share_weight = 0 gives every carrier the full weight).
   Lineage caveat: the walk stops at the nearest ancestor found in the table. A table of members only would hand a
   child of an unbound parent to a bound grandparent; particles known to have existed without an object (the unbound
   members of FOF groups, which the keyed catalogue lists) therefore belong in the table with object HBT_NONE.
   Which rank is passed (over all types of the object, or within the particle's type as GADGET-4's post-processing
   does) is the caller's choice.
   Device-safe: hbt_track_weight, hbt_history_lookup; hbt_history_match is a parallel_for with two count reductions.
   hbt_history_build and hbt_descendant_links sort on the host for now (Kokkos::sort later). No MPI, no GIZMO globals. */
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <algorithm>
#include <utility>
#include <vector>
#include "hbt_key.h"

#define HBT_NONE (-1LL)
#ifndef HBT_CATALOGUE_ONLY_FIRST
#define HBT_CATALOGUE_ONLY_FIRST 1000   /* catalogue-only calls between snapshots (OutputDir/hbt_catalogues.txt) */
#endif

/* candidate previous catalogue numbers for output num at time_now, latest first: listed ones in outdir/hbt_catalogues.txt with
   time < time_now (the last line of a repeated number wins), then unlisted snapshot numbers below num (e.g. standalone runs or seeds) */
static inline std::vector<int> hbt_previous_catalogues_at(const char *outdir, int num, double time_now)
{
    std::vector<std::pair<int, double> > list; char name[2048]; snprintf(name, sizeof(name), "%s/hbt_catalogues.txt", outdir);
    FILE *fd = fopen(name, "r");
    if(fd)
    {
        int k; double t;
        while(fscanf(fd, "%d %lg", &k, &t) == 2)
        {
            size_t i = 0; while(i < list.size() && list[i].first != k) {i++;}
            if(i < list.size()) {list[i].second = t;} else {list.push_back(std::make_pair(k, t));}
        }
        fclose(fd);
    }
    std::vector<std::pair<double, int> > earlier; std::vector<char> listed(HBT_CATALOGUE_ONLY_FIRST, 0);
    for(const auto &e : list) {if(e.first >= 0 && e.first < HBT_CATALOGUE_ONLY_FIRST) {listed[e.first] = 1;} if(e.first != num && e.second < time_now) {earlier.push_back(std::make_pair(e.second, e.first));}}
    std::sort(earlier.begin(), earlier.end()); std::vector<int> out;
    for(size_t i = earlier.size(); i > 0; i--) {out.push_back(earlier[i - 1].second);}
    for(int k = (num < HBT_CATALOGUE_ONLY_FIRST ? num : HBT_CATALOGUE_ONLY_FIRST) - 1; k >= 0; k--) {if(!listed[k]) {out.push_back(k);}}
    return out;
}

typedef struct
{
    int ntrack;      /* number of most-bound particles of an object that carry weight */
    double exponent; /* weight = 1 / (1 + rank^exponent) */
    int lineage;     /* 1: a key absent from the previous catalogue is looked up through its ancestors */
    int share_weight; /* 1: the weight of a previous member is divided by the number of its current carriers */
    int fallback;     /* 1: an object without a link from its tracked members is linked through all its shared members (needs the all-member ranks) */
} hbt_history_params;

/* GADGET-4: NUM_MOST_BOUND_PARTICLES_USED_FOR_TRACKING 16 (mergertree.h:25), exponent 0.5 (descendant.cc:186) */
static inline hbt_history_params hbt_history_params_default(void) {hbt_history_params p; p.ntrack = 16; p.exponent = 0.5; p.lineage = 1; p.share_weight = 1; p.fallback = 1; return p;}

KOKKOS_INLINE_FUNCTION double hbt_track_weight(long long rank, const hbt_history_params &par)
{
    return (rank >= 0 && rank < par.ntrack) ? 1. / (1. + pow((double)rank, par.exponent)) : 0.;
}

/* sorts the table (keys with their object number and rank) by key; work: room for n entries; returns the number of duplicate keys */
static inline long hbt_history_build(hbt_key_t *keys, long long *sub, long long *rank, long n, long *work)
{
    for(long i = 0; i < n; i++) {work[i] = i;}
    std::sort(work, work + n, [keys](long a, long b) {const int c = hbt_key_cmp(keys[a], keys[b]); return c ? (c < 0) : (a < b);});
    /* apply the permutation in place, cycle by cycle */
    for(long i = 0; i < n; i++)
    {
        if(work[i] < 0) {continue;}
        long j = i; const hbt_key_t k0 = keys[i]; const long long s0 = sub[i], r0 = rank[i];
        while(work[j] != i) {const long src = work[j]; keys[j] = keys[src]; sub[j] = sub[src]; rank[j] = rank[src]; work[j] = -1; j = src;}
        keys[j] = k0; sub[j] = s0; rank[j] = r0; work[j] = -1;
    }
    return hbt_count_adjacent_duplicates(keys, n);
}

/* table index of key k, or of its nearest ancestor with the lineage rule; -1 if none; *exact = 1 if k itself is in the table */
KOKKOS_INLINE_FUNCTION long hbt_history_lookup(const hbt_key_t *keys, long n, hbt_key_t k, int lineage, int *exact)
{
    long idx = hbt_key_find(keys, n, k);
    *exact = (idx >= 0);
    if(idx < 0 && lineage) {idx = hbt_key_find_lineage(keys, n, k);}
    return idx;
}

/* out_sub[i], out_rank[i] = previous object and rank of query[i], out_idx[i] its table entry; HBT_NONE (-1 for the
   entry) if it has no previous object, also when the entry found is one without an object.
   nexact, nlineage: queries given an object through their own key / through an ancestor */
static inline void hbt_history_match(const hbt_history_params &par, const hbt_key_t *keys, const long long *sub, const long long *rank, long n,
                                     const hbt_key_t *query, long nquery, long long *out_sub, long long *out_rank, long *out_idx, long *nexact, long *nlineage)
{
    long ne = 0, nl = 0;
    for(long i = 0; i < nquery; i++)
    {
        int exact; long idx = hbt_history_lookup(keys, n, query[i], par.lineage, &exact);
        if(idx >= 0 && sub[idx] == HBT_NONE) {idx = -1;}
        out_sub[i] = (idx >= 0) ? sub[idx] : HBT_NONE; out_rank[i] = (idx >= 0) ? rank[idx] : HBT_NONE; out_idx[i] = idx;
        if(idx >= 0) {if(exact) {ne++;} else {nl++;}}
    }
    *nexact = ne; *nlineage = nl;
}

/* carriers[i] = number of the n rows that share row i's table entry idx[i] (all idx >= 0); count: work array of ntable entries */
static inline void hbt_history_carrier_counts(const long *idx, long n, long ntable, long long *count, long long *carriers)
{
    for(long t = 0; t < ntable; t++) {count[t] = 0;}
    for(long i = 0; i < n; i++) {count[idx[i]]++;}
    for(long i = 0; i < n; i++) {carriers[i] = count[idx[i]];}
}

/* best[a] = object b with the largest score sum over the rows (a, b), rows given through ord sorted by (a, b, rank).
   share: per-row divisor of the weight, or NULL. mass: per-row mass, or NULL: equal positive scores go to the pair
   that shares more mass, then to the lower b (without mass: to the lower b).
   nocut = 0: weights of the tracked members (rank < ntrack), all objects a are decided.
   nocut = 1 (fallback): weights of all ranks >= 0, and only objects with only[a] != 0 are decided; the others keep best[a]. */
static inline void hbt_max_score_partner(const hbt_history_params &par, const long long *a, const long long *b, const long long *rank, const long long *share,
                                         const double *mass, const long *ord, long n, long long na, long long *best, int nocut, const char *only)
{
    if(!nocut) {for(long long i = 0; i < na; i++) {best[i] = HBT_NONE;}}
    double best_score = 0, best_mass = 0;
    long i = 0;
    while(i < n)
    {
        const long long ai = a[ord[i]], bi = b[ord[i]];
        if(i == 0 || a[ord[i - 1]] != ai) {best_score = 0; best_mass = 0;}
        double score = 0, msum = 0;
        while(i < n && a[ord[i]] == ai && b[ord[i]] == bi)
        {
            const long long r = rank[ord[i]];
            const double w = nocut ? ((r >= 0) ? 1. / (1. + pow((double)r, par.exponent)) : 0.) : hbt_track_weight(r, par);
            score += w / (share ? (double)share[ord[i]] : 1.); if(mass) {msum += mass[ord[i]];}
            i++;
        }
        if(nocut && !only[ai]) {continue;}
        if(score > best_score || (score == best_score && score > 0 && msum > best_mass)) {best_score = score; best_mass = msum; best[ai] = bi;}
    }
}

/* Links between nprev previous and ncurr current objects from n rows. carriers: per row, the number of current
   carriers of its previous member (hbt_history_carrier_counts), used if par.share_weight; NULL counts as 1.
   mass (per row, or NULL): decides equal scores (see hbt_max_score_partner).
   prev_rank_all, curr_rank_all (per row, or NULL): ranks over all members of the object; with par.fallback an object
   that gets no link from its tracked members is linked through all its shared members with these ranks;
   desc_fallback[nprev], prog_fallback[ncurr] (or NULL) flag such links.
   Outputs (HBT_NONE where empty): desc, first_desc, next_prog per previous object; prog, first_prog, next_desc per
   current object. work: room for n entries. Returns 0, or -1 (nothing written) if a row has an object number out of range. */
static inline int hbt_descendant_links_ext(const hbt_history_params &par, const long long *prev_sub, const long long *prev_rank, const long long *curr_sub,
                                           const long long *curr_rank, const long long *carriers, const double *mass, const long long *prev_rank_all,
                                           const long long *curr_rank_all, long n, long long nprev, long long ncurr, long long *desc, long long *first_desc,
                                           long long *next_prog, long long *prog, long long *first_prog, long long *next_desc, char *desc_fallback, char *prog_fallback, long *work)
{
    long nbad = 0;
    for(long i = 0; i < n; i++) {if(prev_sub[i] < 0 || prev_sub[i] >= nprev || curr_sub[i] < 0 || curr_sub[i] >= ncurr || (carriers && carriers[i] < 1)) {nbad++;}}
    if(nbad > 0) {return -1;}
    const long long *share = par.share_weight ? carriers : (const long long *)0;
    for(long long p = 0; p < nprev; p++) {if(desc_fallback) {desc_fallback[p] = 0;}}
    for(long long c = 0; c < ncurr; c++) {if(prog_fallback) {prog_fallback[c] = 0;}}
    auto sorted_by = [&](const long long *a, const long long *b, const long long *rank)
    {
        for(long i = 0; i < n; i++) {work[i] = i;}
        std::sort(work, work + n, [=](long x, long y) {
            if(a[x] != a[y]) {return a[x] < a[y];}
            if(b[x] != b[y]) {return b[x] < b[y];}
            if(rank[x] != rank[y]) {return rank[x] < rank[y];}
            if(mass && mass[x] != mass[y]) {return mass[x] < mass[y];}   /* rows equal in all keys have equal weight and mass: their order cannot change a sum */
            return x < y;});
    };
    sorted_by(prev_sub, curr_sub, prev_rank);
    hbt_max_score_partner(par, prev_sub, curr_sub, prev_rank, share, mass, work, n, nprev, desc, 0, (const char *)0);
    sorted_by(curr_sub, prev_sub, curr_rank);
    hbt_max_score_partner(par, curr_sub, prev_sub, curr_rank, (const long long *)0, mass, work, n, ncurr, prog, 0, (const char *)0);
    if(par.fallback && prev_rank_all && curr_rank_all)
    {
        std::vector<char> need(nprev > ncurr ? nprev : ncurr);
        long nneed = 0;
        for(long long p = 0; p < nprev; p++) {need[p] = (desc[p] == HBT_NONE); nneed += need[p];}
        if(nneed > 0)
        {
            sorted_by(prev_sub, curr_sub, prev_rank_all);
            hbt_max_score_partner(par, prev_sub, curr_sub, prev_rank_all, share, mass, work, n, nprev, desc, 1, need.data());
            for(long long p = 0; p < nprev; p++) {if(desc_fallback && need[p] && desc[p] != HBT_NONE) {desc_fallback[p] = 1;}}
        }
        nneed = 0;
        for(long long c = 0; c < ncurr; c++) {need[c] = (prog[c] == HBT_NONE); nneed += need[c];}
        if(nneed > 0)
        {
            sorted_by(curr_sub, prev_sub, curr_rank_all);
            hbt_max_score_partner(par, curr_sub, prev_sub, curr_rank_all, (const long long *)0, mass, work, n, ncurr, prog, 1, need.data());
            for(long long c = 0; c < ncurr; c++) {if(prog_fallback && need[c] && prog[c] != HBT_NONE) {prog_fallback[c] = 1;}}
        }
    }
    /* chains in increasing number: walking down, each object becomes the head of its partner's list */
    for(long long c = 0; c < ncurr; c++) {first_prog[c] = HBT_NONE; next_desc[c] = HBT_NONE;}
    for(long long p = 0; p < nprev; p++) {first_desc[p] = HBT_NONE; next_prog[p] = HBT_NONE;}
    for(long long p = nprev - 1; p >= 0; p--) {if(desc[p] != HBT_NONE) {next_prog[p] = first_prog[desc[p]]; first_prog[desc[p]] = p;}}
    for(long long c = ncurr - 1; c >= 0; c--) {if(prog[c] != HBT_NONE) {next_desc[c] = first_desc[prog[c]]; first_desc[prog[c]] = c;}}
    return 0;
}

/* the same with GADGET-4's rules only: equal scores to the lower number, no fallback */
static inline int hbt_descendant_links(const hbt_history_params &par, const long long *prev_sub, const long long *prev_rank, const long long *curr_sub,
                                       const long long *curr_rank, const long long *carriers, long n, long long nprev, long long ncurr, long long *desc,
                                       long long *first_desc, long long *next_prog, long long *prog, long long *first_prog, long long *next_desc, long *work)
{
    return hbt_descendant_links_ext(par, prev_sub, prev_rank, curr_sub, curr_rank, carriers, (const double *)0, (const long long *)0, (const long long *)0, n, nprev, ncurr,
                                    desc, first_desc, next_prog, prog, first_prog, next_desc, (char *)0, (char *)0, work);
}


#endif
